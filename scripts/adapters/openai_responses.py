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


class OpenAIResponsesAdapter(BaseAdapter):
    protocol = ProtocolType.OPENAI_RESPONSES

    def endpoint_url(self) -> str:
        return resolve_endpoint(self.config.base_url, "/v1/responses", "/responses")

    def build_headers(self) -> dict[str, str]:
        headers = super().build_headers()
        if self.config.api_key and not has_header_case_insensitive(headers, "Authorization"):
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _build_input(self, request: AuditRequest) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if request.extra_input_items:
            items.extend(request.extra_input_items)

        for msg in request.messages:
            if msg.raw_items:
                items.extend(msg.raw_items)
                if msg.role == "assistant":
                    continue

            if msg.role == "system":
                items.append({"role": "developer", "content": msg.content})
            elif msg.role == "user":
                items.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                if msg.content:
                    items.append({"role": "assistant", "content": msg.content})
                for tc in msg.tool_calls:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": (
                                json.dumps(tc.arguments)
                                if isinstance(tc.arguments, dict)
                                else (tc.raw_arguments or str(tc.arguments))
                            ),
                        }
                    )
            elif msg.role == "tool":
                for tr in msg.tool_results:
                    items.append(
                        {
                            "type": "function_call_output",
                            "call_id": tr.call_id,
                            "output": tr.content,
                        }
                    )
        return items

    def _build_payload(
        self,
        request: AuditRequest,
        omit_temperature: bool = False,
        omit_strict: bool = False,
        omit_include: bool = False,
    ) -> dict[str, Any]:
        stream = request.stream and self.config.stream
        payload: dict[str, Any] = {
            "model": self.config.model,
            "input": self._build_input(request),
            "max_output_tokens": request.max_tokens,
        }
        if request.system_prompt:
            payload["instructions"] = request.system_prompt
        if request.temperature is not None and not omit_temperature:
            payload["temperature"] = request.temperature
        if request.previous_response_id:
            payload["previous_response_id"] = request.previous_response_id

        if request.tools:
            payload["tools"] = []
            for t in request.tools:
                tool_obj: dict[str, Any] = {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
                if t.strict and not omit_strict:
                    tool_obj["strict"] = True
                payload["tools"].append(tool_obj)

        if request.tool_choice:
            if request.tool_choice in ("auto", "none", "required"):
                payload["tool_choice"] = request.tool_choice
            else:
                payload["tool_choice"] = {"type": "function", "name": request.tool_choice}

        if request.reasoning:
            r_obj: dict[str, Any] = {}
            if request.reasoning.effort is not None:
                r_obj["effort"] = request.reasoning.effort
            elif request.reasoning.budget_tokens is not None:
                b = request.reasoning.budget_tokens
                r_obj["effort"] = "low" if b <= 1024 else ("medium" if b <= 4096 else "high")
            if r_obj:
                payload["reasoning"] = r_obj
            if request.reasoning.include_encrypted and not omit_include:
                payload["include"] = ["reasoning.encrypted_content"]

        if stream:
            payload["stream"] = True

        return payload

    def _extract_output_items(
        self, output_items: list[dict[str, Any]]
    ) -> tuple[str, str, list[dict[str, Any]], list[ToolCall]]:
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        encrypted_reasoning: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []

        for idx, item in enumerate(output_items):
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "message":
                for c in item.get("content") or []:
                    if isinstance(c, dict) and c.get("type") in ("output_text", "text"):
                        t = c.get("text")
                        if isinstance(t, str):
                            text_parts.append(t)
            elif itype == "reasoning":
                for s in item.get("summary") or []:
                    if isinstance(s, dict) and isinstance(s.get("text"), str):
                        reasoning_parts.append(s["text"])
                for c in item.get("content") or []:
                    if isinstance(c, dict) and isinstance(c.get("text"), str):
                        reasoning_parts.append(c["text"])
                encrypted_reasoning.append(
                    {
                        "id": item.get("id"),
                        "encrypted_content": item.get("encrypted_content"),
                        "raw_item": item,
                    }
                )
            elif itype == "function_call":
                raw_args = item.get("arguments", "")
                if isinstance(raw_args, dict):
                    args_val: dict[str, Any] | str = raw_args
                    raw_str = json.dumps(raw_args)
                else:
                    raw_str = str(raw_args or "")
                    maybe = safe_json_loads(raw_str)
                    args_val = maybe if isinstance(maybe, dict) else raw_str
                tool_calls.append(
                    ToolCall(
                        id=str(item.get("call_id") or item.get("id") or f"call_{idx}"),
                        name=str(item.get("name") or ""),
                        arguments=args_val,
                        raw_arguments=raw_str,
                    )
                )

        return "".join(text_parts), "\n".join(p for p in reasoning_parts if p), encrypted_reasoning, tool_calls

    def _parse_usage(self, data: dict[str, Any], fallback_text: str) -> UsageMetrics:
        usage = data.get("usage")
        if not isinstance(usage, dict):
            est_out = max(1, len(fallback_text) // 4) if fallback_text else 0
            return UsageMetrics(output_tokens=est_out, total_tokens=est_out, estimated=True)

        in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        in_details = usage.get("input_tokens_details") or {}
        out_details = usage.get("output_tokens_details") or {}
        reas_tok = int(out_details.get("reasoning_tokens") or 0)
        cached_tok = int(in_details.get("cached_tokens") or 0)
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

        output_items = data.get("output") or []
        text, reasoning_text, encrypted_reasoning, tool_calls = self._extract_output_items(output_items)
        if not text and isinstance(data.get("output_text"), str):
            text = data["output_text"]

        finish_reason = data.get("status")
        if isinstance(data.get("incomplete_details"), dict) and data["incomplete_details"].get("reason"):
            finish_reason = str(data["incomplete_details"]["reason"])

        err_obj = data.get("error")
        err_msg: str | None = None
        if isinstance(err_obj, dict) and err_obj:
            code = err_obj.get("code") or err_obj.get("type") or "error"
            msg = err_obj.get("message") or json.dumps(err_obj, ensure_ascii=False)
            err_msg = f"{code}: {msg}"
        elif err_obj:
            err_msg = str(err_obj)
        elif data.get("status") == "failed":
            err_msg = "Response status is 'failed'"

        usage = self._parse_usage(data, text + reasoning_text)
        tps = compute_tps(usage.output_tokens, total_ms, total_ms, ttft_estimated=True)

        return NormalizedResponse(
            protocol=self.protocol,
            requested_model=self.config.model,
            response_model=data.get("model"),
            response_id=data.get("id"),
            text=text,
            reasoning_text=reasoning_text,
            reasoning_field_source="reasoning_summary" if reasoning_text else None,
            encrypted_reasoning=encrypted_reasoning,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            ttft_ms=total_ms,
            total_ms=total_ms,
            tokens_per_sec=tps,
            ttft_estimated=True,
            error=err_msg,
            raw_response=data,
        )

    async def _parse_stream(self, resp: httpx.Response, t0: float) -> NormalizedResponse:
        text_deltas: list[str] = []
        reasoning_deltas: list[str] = []
        completed_resp: dict[str, Any] | None = None
        done_items: list[dict[str, Any]] = []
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
            is_placeholder = bool(chunk.get("sub2api_placeholder"))

            if etype in ("response.output_text.delta", "response.text.delta"):
                delta = chunk.get("delta")
                if isinstance(delta, str) and delta and not is_placeholder:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    text_deltas.append(delta)
            elif "reasoning" in etype and etype.endswith(".delta"):
                delta = chunk.get("delta")
                if isinstance(delta, str) and delta and not is_placeholder:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    reasoning_deltas.append(delta)
            elif etype == "response.function_call_arguments.delta":
                if first_token_t is None and not is_placeholder:
                    first_token_t = time.perf_counter()
            elif etype == "response.output_item.done":
                item = chunk.get("item")
                if isinstance(item, dict):
                    done_items.append(item)
            elif etype in ("response.completed", "response.done", "response.incomplete", "response.failed"):
                if isinstance(chunk.get("response"), dict):
                    completed_resp = chunk["response"]
                else:
                    completed_resp = chunk
            elif etype == "error":
                completed_resp = {"status": "failed", "error": chunk.get("error") or chunk}

        total_ms = (time.perf_counter() - t0) * 1000.0
        ttft_estimated = first_token_t is None
        ttft_ms = total_ms if first_token_t is None else (first_token_t - t0) * 1000.0

        if completed_resp is not None:
            norm = self._parse_non_stream(completed_resp, total_ms)
            if not norm.text and text_deltas:
                norm.text = "".join(text_deltas)
            if not norm.reasoning_text and reasoning_deltas:
                norm.reasoning_text = "".join(reasoning_deltas)
                norm.reasoning_field_source = "reasoning_summary"
            norm.ttft_ms = ttft_ms
            norm.ttft_estimated = ttft_estimated
            norm.tokens_per_sec = compute_tps(
                norm.usage.output_tokens, ttft_ms, total_ms, ttft_estimated=ttft_estimated
            )
            norm.http_status = resp.status_code
            return norm

        text, reasoning_text, encrypted_reasoning, tool_calls = self._extract_output_items(done_items)
        if not text:
            text = "".join(text_deltas)
        if not reasoning_text:
            reasoning_text = "".join(reasoning_deltas)
        usage = self._parse_usage({}, text + reasoning_text)
        tps = compute_tps(usage.output_tokens, ttft_ms, total_ms, ttft_estimated=ttft_estimated)

        return NormalizedResponse(
            protocol=self.protocol,
            requested_model=self.config.model,
            text=text,
            reasoning_text=reasoning_text,
            reasoning_field_source="reasoning_summary" if reasoning_text else None,
            encrypted_reasoning=encrypted_reasoning,
            tool_calls=tool_calls,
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

        omit_temp = False
        omit_strict = False
        omit_include = False

        for _ in range(4):
            payload = self._build_payload(
                request,
                omit_temperature=omit_temp,
                omit_strict=omit_strict,
                omit_include=omit_include,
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
            if "temperature" in err_low and not omit_temp:
                omit_temp = True
                changed = True
            if "strict" in err_low and not omit_strict:
                omit_strict = True
                changed = True
            if "include" in err_low and not omit_include:
                omit_include = True
                changed = True
            if not changed:
                return resp

        return resp
