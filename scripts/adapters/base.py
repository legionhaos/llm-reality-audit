from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Callable, Optional
from urllib.parse import urlparse, urlunparse

import httpx

from scripts.config import AuditConfig, redact_headers, redact_url
from scripts.models import AuditRequest, NormalizedResponse, ProtocolType, UsageMetrics

KNOWN_ENDPOINT_SUFFIXES = (
    "/v1/chat/completions",
    "/chat/completions",
    "/v1/responses",
    "/responses",
    "/v1/messages",
    "/messages",
)


def strip_known_suffix(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    for suffix in KNOWN_ENDPOINT_SUFFIXES:
        if url.endswith(suffix):
            return url[: -len(suffix)].rstrip("/")
    return url


def resolve_endpoint(base_url: str, v1_suffix: str, bare_suffix: str) -> str:
    """Resolve an endpoint URL cleanly regardless of whether base_url includes /v1 or full path."""
    raw = base_url.strip().rstrip("/")
    if raw.endswith(v1_suffix) or raw.endswith(bare_suffix):
        return raw
    cleaned = strip_known_suffix(raw)
    if cleaned.endswith("/v1"):
        return f"{cleaned}{bare_suffix}"
    return f"{cleaned}{v1_suffix}"


async def iter_sse_events(response: httpx.Response) -> AsyncIterator[tuple[Optional[str], str]]:
    """Yield (event_name, data_str) tuples from an SSE stream."""
    event_name: Optional[str] = None
    data_lines: list[str] = []

    async for line in response.aiter_lines():
        if line == "":
            if data_lines or event_name is not None:
                yield event_name, "\n".join(data_lines)
                event_name = None
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))

    if data_lines or event_name is not None:
        yield event_name, "\n".join(data_lines)


def safe_json_loads(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return None


def compute_tps(output_tokens: int, ttft_ms: float, total_ms: float, ttft_estimated: bool) -> float:
    if output_tokens <= 0 or total_ms <= 0:
        return 0.0
    if not ttft_estimated and total_ms > ttft_ms and output_tokens > 1:
        gen_sec = max((total_ms - ttft_ms) / 1000.0, 0.001)
        return round(output_tokens / gen_sec, 2)
    return round(output_tokens / max(total_ms / 1000.0, 0.001), 2)


def has_header_case_insensitive(headers: dict[str, str], name: str) -> bool:
    target = name.lower()
    return any(k.lower() == target for k in headers)


class _LineReplayResponse:
    """Wrap an httpx.Response after peeking leading lines without re-opening aiter_lines()."""

    def __init__(self, inner: httpx.Response, prefetched: list[str], rest_iter: AsyncIterator[str]) -> None:
        self._inner = inner
        self._prefetched = prefetched
        self._rest_iter = rest_iter

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def aiter_lines(self) -> AsyncIterator[str]:
        for line in self._prefetched:
            yield line
        async for line in self._rest_iter:
            yield line


class BaseAdapter(ABC):
    protocol: ProtocolType

    def __init__(
        self,
        config: AuditConfig,
        client: Optional[httpx.AsyncClient] = None,
        raw_logger: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.config = config
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(config.timeout))
        self.raw_logger = raw_logger

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    def build_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        headers.update(self.config.effective_headers())
        return headers

    def _log_exchange(
        self,
        test_id: str,
        url: str,
        req_headers: dict[str, str],
        payload: dict[str, Any],
        response: NormalizedResponse,
    ) -> None:
        if self.raw_logger is None:
            return
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "test_id": test_id,
            "protocol": self.protocol.value,
            "url": redact_url(url),
            "request_headers": redact_headers(req_headers),
            "request_body": payload,
            "http_status": response.http_status,
            "response_model": response.response_model,
            "ttft_ms": round(response.ttft_ms, 2),
            "total_ms": round(response.total_ms, 2),
            "tokens_per_sec": response.tokens_per_sec,
            "usage": response.usage.model_dump(),
            "finish_reason": response.finish_reason,
            "error": response.error,
            "response_text": response.text,
            "reasoning_text": response.reasoning_text,
            "tool_calls": [tc.model_dump() for tc in response.tool_calls],
            "raw_response": response.raw_response,
        }
        self.raw_logger(entry)

    async def _send_json_or_stream(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        stream: bool,
        parse_non_stream: Callable[[Any, float], NormalizedResponse],
        parse_stream: Callable[[httpx.Response, float], Any],
        test_id: str = "",
    ) -> NormalizedResponse:
        t0 = time.perf_counter()
        try:
            if stream:
                stream_headers = dict(headers)
                stream_headers["Accept"] = "text/event-stream, application/json"
                async with self.client.stream("POST", url, headers=stream_headers, json=payload) as resp:
                    ctype = resp.headers.get("content-type", "").lower()
                    if resp.status_code >= 400:
                        raw_body = (await resp.aread()).decode("utf-8", errors="replace")
                        total_ms = (time.perf_counter() - t0) * 1000.0
                        parsed_err = safe_json_loads(raw_body)
                        norm = NormalizedResponse(
                            protocol=self.protocol,
                            requested_model=self.config.model,
                            http_status=resp.status_code,
                            total_ms=total_ms,
                            ttft_ms=total_ms,
                            ttft_estimated=True,
                            error=f"HTTP {resp.status_code}: {raw_body[:500]}",
                            raw_request=payload,
                            raw_response=parsed_err if parsed_err is not None else raw_body,
                            raw_headers=dict(resp.headers),
                        )
                        self._log_exchange(test_id, url, stream_headers, payload, norm)
                        return norm

                    if "text/event-stream" in ctype:
                        line_iter = resp.aiter_lines()
                        prefetched: list[str] = []
                        first_non_empty = ""
                        async for line in line_iter:
                            prefetched.append(line)
                            if line.strip():
                                first_non_empty = line.lstrip()
                                break
                        if first_non_empty.startswith(("{", "[")):
                            rest_lines = [line async for line in line_iter]
                            total_ms = (time.perf_counter() - t0) * 1000.0
                            raw_text = "\n".join(prefetched + rest_lines)
                            body_json = safe_json_loads(raw_text)
                            if body_json is None:
                                norm = NormalizedResponse(
                                    protocol=self.protocol,
                                    requested_model=self.config.model,
                                    http_status=resp.status_code,
                                    total_ms=total_ms,
                                    ttft_ms=total_ms,
                                    ttft_estimated=True,
                                    error=f"Malformed JSON in text/event-stream body: {raw_text[:300]}",
                                    raw_request=payload,
                                    raw_response=raw_text,
                                    raw_headers=dict(resp.headers),
                                )
                            else:
                                norm = parse_non_stream(body_json, total_ms)
                                norm.http_status = resp.status_code
                                norm.raw_request = payload
                                norm.raw_headers = dict(resp.headers)
                            self._log_exchange(test_id, url, stream_headers, payload, norm)
                            return norm

                        replay = _LineReplayResponse(resp, prefetched, line_iter)
                        norm = await parse_stream(replay, t0)
                        norm.raw_request = payload
                        norm.raw_headers = dict(resp.headers)
                        self._log_exchange(test_id, url, stream_headers, payload, norm)
                        return norm

                    body_bytes = await resp.aread()
                    total_ms = (time.perf_counter() - t0) * 1000.0
                    body_text = body_bytes.decode("utf-8", errors="replace")
                    body_json = safe_json_loads(body_text)
                    if body_json is None:
                        norm = NormalizedResponse(
                            protocol=self.protocol,
                            requested_model=self.config.model,
                            http_status=resp.status_code,
                            total_ms=total_ms,
                            ttft_ms=total_ms,
                            ttft_estimated=True,
                            error=f"Non-JSON response: {body_text[:400]}",
                            raw_request=payload,
                            raw_response=body_text,
                            raw_headers=dict(resp.headers),
                        )
                    else:
                        norm = parse_non_stream(body_json, total_ms)
                        norm.http_status = resp.status_code
                        norm.raw_request = payload
                        norm.raw_headers = dict(resp.headers)
                    self._log_exchange(test_id, url, stream_headers, payload, norm)
                    return norm

            resp = await self.client.post(url, headers=headers, json=payload)
            total_ms = (time.perf_counter() - t0) * 1000.0
            body_text = resp.text
            body_json = safe_json_loads(body_text)
            if resp.status_code >= 400:
                norm = NormalizedResponse(
                    protocol=self.protocol,
                    requested_model=self.config.model,
                    http_status=resp.status_code,
                    total_ms=total_ms,
                    ttft_ms=total_ms,
                    ttft_estimated=True,
                    error=f"HTTP {resp.status_code}: {body_text[:500]}",
                    raw_request=payload,
                    raw_response=body_json if body_json is not None else body_text,
                    raw_headers=dict(resp.headers),
                )
            elif body_json is None:
                norm = NormalizedResponse(
                    protocol=self.protocol,
                    requested_model=self.config.model,
                    http_status=resp.status_code,
                    total_ms=total_ms,
                    ttft_ms=total_ms,
                    ttft_estimated=True,
                    error=f"Non-JSON response: {body_text[:400]}",
                    raw_request=payload,
                    raw_response=body_text,
                    raw_headers=dict(resp.headers),
                )
            else:
                norm = parse_non_stream(body_json, total_ms)
                norm.http_status = resp.status_code
                norm.raw_request = payload
                norm.raw_headers = dict(resp.headers)
            self._log_exchange(test_id, url, headers, payload, norm)
            return norm
        except httpx.HTTPError as exc:
            total_ms = (time.perf_counter() - t0) * 1000.0
            norm = NormalizedResponse(
                protocol=self.protocol,
                requested_model=self.config.model,
                http_status=0,
                total_ms=total_ms,
                ttft_ms=total_ms,
                ttft_estimated=True,
                error=f"Transport error ({type(exc).__name__}): {exc}",
                raw_request=payload,
            )
            self._log_exchange(test_id, url, headers, payload, norm)
            return norm

    @abstractmethod
    async def complete(self, request: AuditRequest) -> NormalizedResponse:
        raise NotImplementedError
