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


class OpenAIChatAdapter(BaseAdapter):
    protocol = ProtocolType.OPENAI_CHAT

    def endpoint_url(self) -> str:
        return resolve_endpoint(self.config.base_url, "/v1/chat/completions", "/chat/completions")

    def build_headers(self) -> dict[str, str]:
        headers = super().build_headers()
        if self.config.api_key and not has_header_case_insensitive(headers, "Authorization"):
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _build_messages(self, request: AuditRequest) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})

        for msg in request.messages:
            if msg.role == "tool" and msg.tool_results:
                for tr in msg.tool_results:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tr.call_id,
                            "content": tr.content,
                        }
                    )
                continue

            item: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.role == "assistant" and msg.tool_calls:
                item["content"] = msg.content if msg.content else None
                item["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": (
                                json.dumps(tc.arguments)
                                if isinstance(tc.arguments, dict)
                                else (tc.raw_arguments or str(tc.arguments))
                            ),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            messages.append(item)
        return messages

    def _build_payload(
        self,
        request: AuditRequest,
        use_max_completion_tokens: bool = False,
        omit_temperature: bool = False,
        omit_stream_options: bool = False,
        omit_strict: bool = False,
    ) -> dict[str, Any]:
        stream = request.stream and self.config.stream
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._build_messages(request),
        }
        if use_max_completion_tokens:
            payload["max_completion_tokens"] = request.max_tokens
        else:
            payload["max_tokens"] = request.max_tokens

        if request.temperature is not None and not omit_temperature:
            payload["temperature"] = request.temperature

        if request.tools:
            payload["tools"] = []
            for t in request.tools:
                fn: dict[str, Any] = {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
                if t.strict and not omit_strict:
                    fn["strict"] = True
                payload["tools"].append({"type": "function", "function": fn})

        if request.tool_choice:
            if request.tool_choice in ("auto", "none", "required"):
                payload["tool_choice"] = request.tool_choice
            else:
                payload["tool_choice"] = {
                    "type": "function",
                    "function": {"name": request.tool_choice},
                }

        if request.reasoning:
            if request.reasoning.effort is not None:
                payload["reasoning_effort"] = request.reasoning.effort
            elif request.reasoning.budget_tokens is not None:
                b = request.reasoning.budget_tokens
                payload["reasoning_effort"] = "low" if b <= 1024 else ("medium" if b <= 4096 else "high")

        if stream:
            payload["stream"] = True
            if not omit_stream_options:
                payload["stream_options"] = {"include_usage": True}

        return payload

    def _parse_tool_calls_list(self, raw_tcs: list[dict[str, Any]] | None) -> list[ToolCall]:
        parsed: list[ToolCall] = []
        for idx, tc in enumerate(raw_tcs or []):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", "")
            if isinstance(raw_args, dict):
                args_val: dict[str, Any] | str = raw_args
                raw_str = json.dumps(raw_args)
            else:
                raw_str = str(raw_args or "")
                maybe = safe_json_loads(raw_str)
                args_val = maybe if isinstance(maybe, dict) else raw_str
            parsed.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=str(fn.get("name") or ""),
                    arguments=args_val,
                    raw_arguments=raw_str,
                )
            )
        return parsed

    def _parse_usage(self, data: dict[str, Any], fallback_text: str) -> UsageMetrics:
        usage = data.get("usage")
        if not isinstance(usage, dict):
            est_out = max(1, len(fallback_text) // 4) if fallback_text else 0
            return UsageMetrics(output_tokens=est_out, total_tokens=est_out, estimated=True)

        in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        comp_details = usage.get("completion_tokens_details") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        reas_tok = int(comp_details.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0)
        cached_tok = int(prompt_details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0)
        total_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
        return UsageMetrics(
            input_tokens=in_tok,
            output_tokens=out_tok,
            reasoning_tokens=reas_tok,
            cached_tokens=cached_tok,
            total_tokens=total_tok,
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

        choices = data.get("choices") or []
        msg: dict[str, Any] = {}
        finish_reason = None
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            finish_reason = choices[0].get("finish_reason")

        text = msg.get("content") or ""
        if isinstance(text, list):
            text = "".join(
                part.get("text", "") for part in text if isinstance(part, dict)
            )

        reasoning_text = ""
        reasoning_source = None
        for key in ("reasoning_content", "reasoning", "reasoning_text"):
            val = msg.get(key)
            if isinstance(val, str) and val:
                reasoning_text = val
                reasoning_source = key
                break

        tool_calls = self._parse_tool_calls_list(msg.get("tool_calls"))
        usage = self._parse_usage(data, text + reasoning_text)
        tps = compute_tps(usage.output_tokens, total_ms, total_ms, ttft_estimated=True)

        return NormalizedResponse(
            protocol=self.protocol,
            requested_model=self.config.model,
            response_model=data.get("model"),
            response_id=data.get("id"),
            text=str(text),
            reasoning_text=reasoning_text,
            reasoning_field_source=reasoning_source,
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
        reasoning_parts: list[str] = []
        reasoning_source: str | None = None
        tc_acc: dict[int, dict[str, str]] = {}
        response_model: str | None = None
        response_id: str | None = None
        finish_reason: str | None = None
        usage_dict: dict[str, Any] | None = None
        first_token_t: float | None = None
        last_chunk: Any = None

        async for _event, data_str in iter_sse_events(resp):
            if data_str.strip() == "[DONE]":
                break
            chunk = safe_json_loads(data_str)
            if not isinstance(chunk, dict):
                continue
            last_chunk = chunk
            if chunk.get("model"):
                response_model = chunk.get("model")
            if chunk.get("id"):
                response_id = chunk.get("id")
            if isinstance(chunk.get("usage"), dict):
                usage_dict = chunk["usage"]

            for choice in chunk.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                if choice.get("finish_reason"):
                    finish_reason = choice.get("finish_reason")
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    continue

                content_delta = delta.get("content")
                if isinstance(content_delta, str) and content_delta:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    text_parts.append(content_delta)

                for rkey in ("reasoning_content", "reasoning", "reasoning_text"):
                    rval = delta.get(rkey)
                    if isinstance(rval, str) and rval:
                        if first_token_t is None:
                            first_token_t = time.perf_counter()
                        reasoning_parts.append(rval)
                        reasoning_source = reasoning_source or rkey

                for tc_delta in delta.get("tool_calls") or []:
                    if not isinstance(tc_delta, dict):
                        continue
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    idx = int(tc_delta.get("index", 0))
                    entry = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc_delta.get("id"):
                        entry["id"] = str(tc_delta["id"])
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        entry["arguments"] += str(fn["arguments"])

        total_ms = (time.perf_counter() - t0) * 1000.0
        ttft_estimated = first_token_t is None
        ttft_ms = total_ms if first_token_t is None else (first_token_t - t0) * 1000.0

        text = "".join(text_parts)
        reasoning_text = "".join(reasoning_parts)
        tool_calls = self._parse_tool_calls_list(
            [
                {
                    "id": v["id"] or f"call_{k}",
                    "type": "function",
                    "function": {"name": v["name"], "arguments": v["arguments"]},
                }
                for k, v in sorted(tc_acc.items())
            ]
        )

        usage = self._parse_usage({"usage": usage_dict} if usage_dict else {}, text + reasoning_text)
        tps = compute_tps(usage.output_tokens, ttft_ms, total_ms, ttft_estimated=ttft_estimated)

        return NormalizedResponse(
            protocol=self.protocol,
            requested_model=self.config.model,
            response_model=response_model,
            response_id=response_id,
            text=text,
            reasoning_text=reasoning_text,
            reasoning_field_source=reasoning_source,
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
        url = self.endpoint_url()
        headers = self.build_headers()
        stream = request.stream and self.config.stream

        use_mct = False
        omit_temp = False
        omit_stream_opts = False
        omit_strict = False

        for _ in range(4):
            payload = self._build_payload(
                request,
                use_max_completion_tokens=use_mct,
                omit_temperature=omit_temp,
                omit_stream_options=omit_stream_opts,
                omit_strict=omit_strict,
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
            if "max_completion_tokens" in err_low and not use_mct:
                use_mct = True
                changed = True
            if "temperature" in err_low and not omit_temp:
                omit_temp = True
                changed = True
            if "stream_options" in err_low and not omit_stream_opts:
                omit_stream_opts = True
                changed = True
            if "strict" in err_low and not omit_strict:
                omit_strict = True
                changed = True
            if not changed:
                return resp

        return resp
