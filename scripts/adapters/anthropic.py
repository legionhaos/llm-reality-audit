from __future__ import annotations

import json
import time
from typing import Any

import httpx

from scripts.adapters.base import (
    BaseAdapter,
    compute_tps,
    has_header_case_insensitive,
    iter_sse_events,
    resolve_endpoint,
    safe_json_loads,
)
from scripts.models import (
    AuditRequest,
    NormalizedResponse,
    ProtocolType,
    ToolCall,
    UsageMetrics,
)


class AnthropicAdapter(BaseAdapter):
    protocol = ProtocolType.ANTHROPIC

    def endpoint_url(self) -> str:
        return resolve_endpoint(self.config.base_url, "/v1/messages", "/messages")

    def build_headers(self) -> dict[str, str]:
        headers = super().build_headers()
        if not has_header_case_insensitive(headers, "anthropic-version"):
            headers["anthropic-version"] = "2023-06-01"
        if self.config.api_key:
            if not has_header_case_insensitive(headers, "x-api-key") and not has_header_case_insensitive(
                headers, "Authorization"
            ):
                headers["x-api-key"] = self.config.api_key
        return headers

    def _build_messages(self, request: AuditRequest) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for msg in request.messages:
            if msg.role == "system":
                continue
            if msg.role == "tool" and msg.tool_results:
                blocks = [
                    {
                        "type": "tool_result",
                        "tool_use_id": tr.call_id,
                        "content": tr.content,
                        **({"is_error": True} if tr.is_error else {}),
                    }
                    for tr in msg.tool_results
                ]
                messages.append({"role": "user", "content": blocks})
                continue

            if msg.role == "assistant" and msg.tool_calls:
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    inp = tc.arguments if isinstance(tc.arguments, dict) else (safe_json_loads(tc.raw_arguments) or {})
                    if not isinstance(inp, dict):
                        inp = {}
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": inp,
                        }
                    )
                messages.append({"role": "assistant", "content": blocks})
                continue

            messages.append({"role": msg.role, "content": msg.content})
        return messages

    def _build_payload(
        self,
        request: AuditRequest,
        omit_thinking: bool = False,
        omit_temperature: bool = False,
    ) -> dict[str, Any]:
        stream = request.stream and self.config.stream
        max_tokens = request.max_tokens
        thinking_budget: int | None = None

        if request.reasoning and not omit_thinking:
            if request.reasoning.budget_tokens and request.reasoning.budget_tokens > 0:
                thinking_budget = max(1024, request.reasoning.budget_tokens)
            elif request.reasoning.effort in ("medium", "high"):
                thinking_budget = 4096 if request.reasoning.effort == "high" else 2048

        if thinking_budget is not None:
            max_tokens = max(max_tokens, thinking_budget + 1024)

        payload: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_tokens,
            "messages": self._build_messages(request),
        }

        sys_parts: list[str] = []
        if request.system_prompt:
            sys_parts.append(request.system_prompt)
        for msg in request.messages:
            if msg.role == "system" and msg.content:
                sys_parts.append(msg.content)
        if sys_parts:
            payload["system"] = "\n\n".join(sys_parts)

        if thinking_budget is not None:
            payload["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
        elif request.temperature is not None and not omit_temperature:
            payload["temperature"] = request.temperature

        if request.tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in request.tools
            ]

        if request.tool_choice:
            if request.tool_choice == "auto":
                payload["tool_choice"] = {"type": "auto"}
            elif request.tool_choice == "required":
                payload["tool_choice"] = {"type": "any"}
            elif request.tool_choice != "none":
                payload["tool_choice"] = {"type": "tool", "name": request.tool_choice}

        if stream:
            payload["stream"] = True

        return payload

    def _parse_usage(self, usage_obj: dict[str, Any] | None, text: str, reasoning_text: str) -> UsageMetrics:
        if not isinstance(usage_obj, dict):
            est_out = max(1, len(text + reasoning_text) // 4) if (text or reasoning_text) else 0
            return UsageMetrics(output_tokens=est_out, total_tokens=est_out, estimated=True)

        in_tok = int(usage_obj.get("input_tokens") or 0)
        out_tok = int(usage_obj.get("output_tokens") or 0)
        cached = int(usage_obj.get("cache_read_input_tokens") or 0)
        reas_tok = int(usage_obj.get("thinking_tokens") or usage_obj.get("reasoning_tokens") or 0)
        if reas_tok == 0 and reasoning_text and out_tok > 0:
            reas_tok = min(out_tok, max(1, len(reasoning_text) // 4))
        return UsageMetrics(
            input_tokens=in_tok,
            output_tokens=out_tok,
            reasoning_tokens=reas_tok,
            cached_tokens=cached,
            total_tokens=in_tok + out_tok + cached,
            estimated=False,
        )

    def _parse_non_stream(self, data: Any, total_ms: float) -> NormalizedResponse:
        if not isinstance(data, dict):
            return NormalizedResponse(
                protocol=self.protocol,
                requested_model=self.config.model,
                total_ms=total_ms,
                ttft_ms=total_ms,
                ttft_estimated=True,
                error="Unexpected non-dict JSON response",
                raw_response=data,
            )

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for idx, block in enumerate(data.get("content") or []):
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text") or ""))
            elif btype == "thinking":
                thinking_parts.append(str(block.get("thinking") or ""))
            elif btype == "tool_use":
                inp = block.get("input")
                raw_str = json.dumps(inp) if isinstance(inp, dict) else str(inp or "")
                tool_calls.append(
                    ToolCall(
                        id=str(block.get("id") or f"toolu_{idx}"),
                        name=str(block.get("name") or ""),
                        arguments=inp if isinstance(inp, dict) else raw_str,
                        raw_arguments=raw_str,
                    )
                )

        text = "".join(text_parts)
        reasoning_text = "\n".join(p for p in thinking_parts if p)
        usage = self._parse_usage(data.get("usage"), text, reasoning_text)
        tps = compute_tps(usage.output_tokens, total_ms, total_ms, ttft_estimated=True)

        return NormalizedResponse(
            protocol=self.protocol,
            requested_model=self.config.model,
            response_model=data.get("model"),
            response_id=data.get("id"),
            text=text,
            reasoning_text=reasoning_text,
            reasoning_field_source="thinking" if reasoning_text else None,
            tool_calls=tool_calls,
            finish_reason=data.get("stop_reason"),
            usage=usage,
            ttft_ms=total_ms,
            total_ms=total_ms,
            tokens_per_sec=tps,
            ttft_estimated=True,
            raw_response=data,
        )

    async def _parse_stream(self, resp: httpx.Response, t0: float) -> NormalizedResponse:
        blocks: dict[int, dict[str, Any]] = {}
        response_model: str | None = None
        response_id: str | None = None
        stop_reason: str | None = None
        usage_acc: dict[str, Any] = {}
        first_token_t: float | None = None
        last_chunk: Any = None

        async for event_name, data_str in iter_sse_events(resp):
            if data_str.strip() == "[DONE]":
                break
            chunk = safe_json_loads(data_str)
            if not isinstance(chunk, dict):
                continue
            last_chunk = chunk
            etype = chunk.get("type") or event_name or ""

            if etype == "message_start":
                msg = chunk.get("message") or {}
                response_model = msg.get("model") or response_model
                response_id = msg.get("id") or response_id
                if isinstance(msg.get("usage"), dict):
                    usage_acc.update(msg["usage"])
            elif etype == "content_block_start":
                idx = int(chunk.get("index", 0))
                cb = dict(chunk.get("content_block") or {})
                if cb.get("type") == "tool_use":
                    cb.setdefault("_input_parts", [])
                blocks[idx] = cb
            elif etype == "content_block_delta":
                idx = int(chunk.get("index", 0))
                delta = chunk.get("delta") or {}
                dtype = delta.get("type")
                blk = blocks.setdefault(idx, {"type": "text", "text": ""})
                if dtype == "text_delta":
                    t = delta.get("text") or ""
                    if t and first_token_t is None:
                        first_token_t = time.perf_counter()
                    blk["text"] = str(blk.get("text") or "") + str(t)
                elif dtype == "thinking_delta":
                    t = delta.get("thinking") or ""
                    if t and first_token_t is None:
                        first_token_t = time.perf_counter()
                    blk["thinking"] = str(blk.get("thinking") or "") + str(t)
                elif dtype == "input_json_delta":
                    p = delta.get("partial_json") or ""
                    if p and first_token_t is None:
                        first_token_t = time.perf_counter()
                    blk.setdefault("_input_parts", []).append(str(p))
            elif etype == "message_delta":
                delta = chunk.get("delta") or {}
                if delta.get("stop_reason"):
                    stop_reason = delta["stop_reason"]
                if isinstance(chunk.get("usage"), dict):
                    usage_acc.update(chunk["usage"])

        total_ms = (time.perf_counter() - t0) * 1000.0
        ttft_estimated = first_token_t is None
        ttft_ms = total_ms if first_token_t is None else (first_token_t - t0) * 1000.0

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for idx in sorted(blocks):
            blk = blocks[idx]
            btype = blk.get("type")
            if btype == "text":
                text_parts.append(str(blk.get("text") or ""))
            elif btype == "thinking":
                thinking_parts.append(str(blk.get("thinking") or ""))
            elif btype == "tool_use":
                raw_json = "".join(blk.get("_input_parts") or [])
                if not raw_json and isinstance(blk.get("input"), dict):
                    inp_val: dict[str, Any] | str = blk["input"]
                    raw_json = json.dumps(inp_val)
                else:
                    maybe = safe_json_loads(raw_json)
                    inp_val = maybe if isinstance(maybe, dict) else raw_json
                tool_calls.append(
                    ToolCall(
                        id=str(blk.get("id") or f"toolu_{idx}"),
                        name=str(blk.get("name") or ""),
                        arguments=inp_val,
                        raw_arguments=raw_json,
                    )
                )

        text = "".join(text_parts)
        reasoning_text = "\n".join(p for p in thinking_parts if p)
        usage = self._parse_usage(usage_acc or None, text, reasoning_text)
        tps = compute_tps(usage.output_tokens, ttft_ms, total_ms, ttft_estimated=ttft_estimated)

        return NormalizedResponse(
            protocol=self.protocol,
            requested_model=self.config.model,
            response_model=response_model,
            response_id=response_id,
            text=text,
            reasoning_text=reasoning_text,
            reasoning_field_source="thinking" if reasoning_text else None,
            tool_calls=tool_calls,
            finish_reason=stop_reason,
            usage=usage,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            tokens_per_sec=tps,
            ttft_estimated=ttft_estimated,
            http_status=resp.status_code,
            raw_response=last_chunk,
        )

    async def complete(self, request: AuditRequest) -> NormalizedResponse:
        url = self.endpoint_url()
        headers = self.build_headers()
        stream = request.stream and self.config.stream

        omit_thinking = False
        omit_temp = False

        for _ in range(3):
            payload = self._build_payload(
                request,
                omit_thinking=omit_thinking,
                omit_temperature=omit_temp,
            )
            resp = await self._send_json_or_stream(
                url=url,
                headers=headers,
                payload=payload,
                stream=stream,
                parse_non_stream=self._parse_non_stream,
                parse_stream=self._parse_stream,
                test_id=request.test_id,
            )
            if resp.http_status != 400 or not resp.error:
                return resp

            err_low = resp.error.lower()
            changed = False
            if "thinking" in err_low and not omit_thinking:
                omit_thinking = True
                changed = True
            if "temperature" in err_low and not omit_temp:
                omit_temp = True
                changed = True
            if not changed:
                return resp

        return resp
