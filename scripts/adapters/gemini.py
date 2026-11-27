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
    safe_json_loads,
    strip_known_suffix,
)
from scripts.models import (
    AuditRequest,
    NormalizedResponse,
    ProtocolType,
    ToolCall,
    UsageMetrics,
)


def _sanitize_gemini_schema(schema: Any) -> Any:
    """Remove JSON Schema fields unsupported by Gemini's OpenAPI subset (e.g. additionalProperties)."""
    if isinstance(schema, list):
        return [_sanitize_gemini_schema(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in ("additionalProperties", "$schema", "strict"):
            continue
        out[k] = _sanitize_gemini_schema(v)
    return out


class GeminiAdapter(BaseAdapter):
    protocol = ProtocolType.GEMINI

    def endpoint_url(self, stream: bool = False) -> str:
        raw = self.config.base_url.strip().rstrip("/")
        if ":generateContent" in raw or ":streamGenerateContent" in raw:
            base = raw.split("?")[0]
            if stream:
                base = base.replace(":generateContent", ":streamGenerateContent")
                return f"{base}?alt=sse"
            base = base.replace(":streamGenerateContent", ":generateContent")
            return base

        cleaned = strip_known_suffix(raw)
        action = ":streamGenerateContent?alt=sse" if stream else ":generateContent"
        if cleaned.endswith("/v1beta") or cleaned.endswith("/v1"):
            return f"{cleaned}/models/{self.config.model}{action}"
        return f"{cleaned}/v1beta/models/{self.config.model}{action}"

    def build_headers(self) -> dict[str, str]:
        headers = super().build_headers()
        if self.config.api_key and "?key=" not in self.config.base_url:
            if not has_header_case_insensitive(headers, "x-goog-api-key") and not has_header_case_insensitive(
                headers, "Authorization"
            ):
                headers["x-goog-api-key"] = self.config.api_key
        return headers

    def _build_payload(
        self,
        request: AuditRequest,
        omit_thinking: bool = False,
    ) -> dict[str, Any]:
        contents: list[dict[str, Any]] = []
        sys_parts: list[str] = []
        if request.system_prompt:
            sys_parts.append(request.system_prompt)

        for msg in request.messages:
            if msg.role == "system":
                if msg.content:
                    sys_parts.append(msg.content)
                continue
            if msg.role == "tool" and msg.tool_results:
                parts = []
                for tr in msg.tool_results:
                    parsed_resp = safe_json_loads(tr.content)
                    resp_obj = parsed_resp if isinstance(parsed_resp, dict) else {"result": tr.content}
                    if tr.is_error and "error" not in resp_obj:
                        resp_obj = {"error": tr.content, **resp_obj}
                    parts.append(
                        {
                            "functionResponse": {
                                "name": tr.name,
                                "response": resp_obj,
                            }
                        }
                    )
                contents.append({"role": "user", "parts": parts})
                continue

            if msg.role == "assistant":
                parts = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    args = tc.arguments if isinstance(tc.arguments, dict) else (safe_json_loads(tc.raw_arguments) or {})
                    if not isinstance(args, dict):
                        args = {}
                    parts.append({"functionCall": {"name": tc.name, "args": args}})
                if parts:
                    contents.append({"role": "model", "parts": parts})
                continue

            contents.append({"role": "user", "parts": [{"text": msg.content}]})

        gen_config: dict[str, Any] = {
            "maxOutputTokens": request.max_tokens,
        }
        if request.temperature is not None:
            gen_config["temperature"] = request.temperature

        if request.reasoning and not omit_thinking:
            budget: int | None = request.reasoning.budget_tokens
            if budget is None and request.reasoning.effort is not None:
                budget_map = {"none": 0, "minimal": 0, "low": 256, "medium": 2048, "high": 4096}
                budget = budget_map.get(request.reasoning.effort, 1024)
            if budget is not None:
                tc_cfg: dict[str, Any] = {"thinkingBudget": budget}
                if budget > 0:
                    tc_cfg["includeThoughts"] = True
                gen_config["thinkingConfig"] = tc_cfg

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_config,
        }

        if sys_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}

        if request.tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": _sanitize_gemini_schema(t.parameters),
                        }
                        for t in request.tools
                    ]
                }
            ]

        if request.tool_choice:
            if request.tool_choice == "auto":
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
            elif request.tool_choice == "required":
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
            elif request.tool_choice == "none":
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
            else:
                payload["toolConfig"] = {
                    "functionCallingConfig": {
                        "mode": "ANY",
                        "allowedFunctionNames": [request.tool_choice],
                    }
                }

        return payload

    def _parse_usage(self, data: dict[str, Any], fallback_text: str) -> UsageMetrics:
        meta = data.get("usageMetadata")
        if not isinstance(meta, dict):
            est_out = max(1, len(fallback_text) // 4) if fallback_text else 0
            return UsageMetrics(output_tokens=est_out, total_tokens=est_out, estimated=True)

        in_tok = int(meta.get("promptTokenCount") or 0)
        cand_tok = int(meta.get("candidatesTokenCount") or 0)
        reas_tok = int(meta.get("thoughtsTokenCount") or 0)
        cached_tok = int(meta.get("cachedContentTokenCount") or 0)
        total_tok = int(meta.get("totalTokenCount") or (in_tok + cand_tok + reas_tok))
        out_tok = cand_tok + reas_tok if cand_tok and reas_tok and (cand_tok + reas_tok <= total_tok) else cand_tok
        return UsageMetrics(
            input_tokens=in_tok,
            output_tokens=out_tok,
            reasoning_tokens=reas_tok,
            cached_tokens=cached_tok,
            total_tokens=total_tok,
            estimated=False,
        )

    def _extract_parts(self, data: dict[str, Any], start_tc_idx: int = 0) -> tuple[str, str, list[ToolCall], str | None]:
        candidates = data.get("candidates") or []
        if not candidates or not isinstance(candidates[0], dict):
            fb = data.get("promptFeedback") or {}
            block = fb.get("blockReason")
            return "", "", [], str(block) if block else None

        cand = candidates[0]
        finish_reason = cand.get("finishReason")
        content = cand.get("content") or {}
        text_parts: list[str] = []
        thought_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for idx, part in enumerate(content.get("parts") or []):
            if not isinstance(part, dict):
                continue
            if part.get("thought") is True:
                if isinstance(part.get("text"), str):
                    thought_parts.append(part["text"])
            elif isinstance(part.get("text"), str):
                text_parts.append(part["text"])
            if "functionCall" in part and isinstance(part["functionCall"], dict):
                fc = part["functionCall"]
                args = fc.get("args")
                raw_str = json.dumps(args) if isinstance(args, dict) else str(args or "")
                tool_calls.append(
                    ToolCall(
                        id=f"call_{start_tc_idx + len(tool_calls)}_{idx}",
                        name=str(fc.get("name") or ""),
                        arguments=args if isinstance(args, dict) else raw_str,
                        raw_arguments=raw_str,
                    )
                )

        return "".join(text_parts), "".join(thought_parts), tool_calls, finish_reason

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

        text, reasoning_text, tool_calls, finish_reason = self._extract_parts(data)
        usage = self._parse_usage(data, text + reasoning_text)
        tps = compute_tps(usage.output_tokens, total_ms, total_ms, ttft_estimated=True)

        return NormalizedResponse(
            protocol=self.protocol,
            requested_model=self.config.model,
            response_model=data.get("modelVersion") or self.config.model,
            response_id=data.get("responseId"),
            text=text,
            reasoning_text=reasoning_text,
            reasoning_field_source="thought_part" if reasoning_text else None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            ttft_ms=total_ms,
            total_ms=total_ms,
            tokens_per_sec=tps,
            ttft_estimated=True,
            raw_response=data,
        )

    async def _parse_stream(self, resp: httpx.Response, t0: float) -> NormalizedResponse:
        text_parts: list[str] = []
        thought_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        finish_reason: str | None = None
        response_model: str | None = None
        response_id: str | None = None
        last_chunk: dict[str, Any] = {}
        first_token_t: float | None = None

        async for _event, data_str in iter_sse_events(resp):
            if data_str.strip() == "[DONE]":
                break
            chunk = safe_json_loads(data_str)
            if not isinstance(chunk, dict):
                continue
            last_chunk = chunk
            if chunk.get("modelVersion"):
                response_model = chunk.get("modelVersion")
            if chunk.get("responseId"):
                response_id = chunk.get("responseId")

            t, th, tcs, fr = self._extract_parts(chunk, start_tc_idx=len(tool_calls))
            if (t or th or tcs) and first_token_t is None:
                first_token_t = time.perf_counter()
            if t:
                text_parts.append(t)
            if th:
                thought_parts.append(th)
            if tcs:
                tool_calls.extend(tcs)
            if fr:
                finish_reason = fr

        total_ms = (time.perf_counter() - t0) * 1000.0
        ttft_estimated = first_token_t is None
        ttft_ms = total_ms if first_token_t is None else (first_token_t - t0) * 1000.0

        text = "".join(text_parts)
        reasoning_text = "".join(thought_parts)
        usage = self._parse_usage(last_chunk, text + reasoning_text)
        tps = compute_tps(usage.output_tokens, ttft_ms, total_ms, ttft_estimated=ttft_estimated)

        return NormalizedResponse(
            protocol=self.protocol,
            requested_model=self.config.model,
            response_model=response_model or self.config.model,
            response_id=response_id,
            text=text,
            reasoning_text=reasoning_text,
            reasoning_field_source="thought_part" if reasoning_text else None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            tokens_per_sec=tps,
            ttft_estimated=ttft_estimated,
            http_status=resp.status_code,
            raw_response=last_chunk,
        )

    async def complete(self, request: AuditRequest) -> NormalizedResponse:
        stream = request.stream and self.config.stream
        url = self.endpoint_url(stream=stream)
        headers = self.build_headers()

        omit_thinking = False
        for _ in range(2):
            payload = self._build_payload(request, omit_thinking=omit_thinking)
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
            if "thinking" in resp.error.lower() and not omit_thinking:
                omit_thinking = True
                continue
            return resp
        return resp
