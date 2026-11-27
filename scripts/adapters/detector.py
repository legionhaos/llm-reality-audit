from __future__ import annotations

from typing import Any, Callable, Optional

import httpx

from scripts.adapters.anthropic import AnthropicAdapter
from scripts.adapters.base import BaseAdapter
from scripts.adapters.gemini import GeminiAdapter
from scripts.adapters.openai_chat import OpenAIChatAdapter
from scripts.adapters.openai_responses import OpenAIResponsesAdapter
from scripts.config import AuditConfig
from scripts.models import AuditRequest, ChatMessage, NormalizedResponse, ProtocolType

ADAPTER_CLASSES: dict[ProtocolType, type[BaseAdapter]] = {
    ProtocolType.OPENAI_CHAT: OpenAIChatAdapter,
    ProtocolType.OPENAI_RESPONSES: OpenAIResponsesAdapter,
    ProtocolType.ANTHROPIC: AnthropicAdapter,
    ProtocolType.GEMINI: GeminiAdapter,
}


def _matches_protocol_schema(protocol: ProtocolType, resp: NormalizedResponse) -> bool:
    if resp.http_status != 200 or resp.error:
        return False
    raw = resp.raw_response
    if not isinstance(raw, dict):
        return False
    if protocol == ProtocolType.OPENAI_CHAT:
        return isinstance(raw.get("choices"), list)
    if protocol == ProtocolType.OPENAI_RESPONSES:
        return (
            isinstance(raw.get("output"), list)
            or isinstance(raw.get("output_text"), str)
            or raw.get("object") == "response"
        )
    if protocol == ProtocolType.ANTHROPIC:
        return raw.get("type") == "message" or isinstance(raw.get("content"), list)
    if protocol == ProtocolType.GEMINI:
        return isinstance(raw.get("candidates"), list)
    return False


def rank_candidate_protocols(base_url: str, model: str) -> list[ProtocolType]:
    url_low = base_url.lower().rstrip("/")
    model_low = model.lower()

    if url_low.endswith("/responses") or url_low.endswith("/v1/responses"):
        return [
            ProtocolType.OPENAI_RESPONSES,
            ProtocolType.OPENAI_CHAT,
            ProtocolType.ANTHROPIC,
            ProtocolType.GEMINI,
        ]
    if url_low.endswith("/messages") or url_low.endswith("/v1/messages"):
        return [
            ProtocolType.ANTHROPIC,
            ProtocolType.OPENAI_CHAT,
            ProtocolType.OPENAI_RESPONSES,
            ProtocolType.GEMINI,
        ]
    if url_low.endswith("/chat/completions") or url_low.endswith("/v1/chat/completions"):
        return [
            ProtocolType.OPENAI_CHAT,
            ProtocolType.OPENAI_RESPONSES,
            ProtocolType.ANTHROPIC,
            ProtocolType.GEMINI,
        ]
    if ":generatecontent" in url_low or ":streamgeneratecontent" in url_low or "generativelanguage.googleapis.com" in url_low:
        return [
            ProtocolType.GEMINI,
            ProtocolType.OPENAI_CHAT,
            ProtocolType.OPENAI_RESPONSES,
            ProtocolType.ANTHROPIC,
        ]
    if "api.anthropic.com" in url_low or model_low.startswith("claude"):
        return [
            ProtocolType.ANTHROPIC,
            ProtocolType.OPENAI_CHAT,
            ProtocolType.OPENAI_RESPONSES,
            ProtocolType.GEMINI,
        ]
    if model_low.startswith("gemini"):
        return [
            ProtocolType.GEMINI,
            ProtocolType.OPENAI_CHAT,
            ProtocolType.OPENAI_RESPONSES,
            ProtocolType.ANTHROPIC,
        ]
    if any(k in model_low for k in ("gpt-5", "gpt-6", "codex", "o1", "o3", "o4")):
        return [
            ProtocolType.OPENAI_RESPONSES,
            ProtocolType.OPENAI_CHAT,
            ProtocolType.ANTHROPIC,
            ProtocolType.GEMINI,
        ]
    return [
        ProtocolType.OPENAI_CHAT,
        ProtocolType.OPENAI_RESPONSES,
        ProtocolType.ANTHROPIC,
        ProtocolType.GEMINI,
    ]


async def detect_protocol(
    config: AuditConfig,
    client: Optional[httpx.AsyncClient] = None,
    raw_logger: Optional[Callable[[dict[str, Any]], None]] = None,
) -> tuple[ProtocolType, list[dict[str, Any]]]:
    """Probe candidate protocols cheaply and return the matching ProtocolType and probe logs."""
    candidates = rank_candidate_protocols(config.base_url, config.model)
    probe_req = AuditRequest(
        messages=[ChatMessage(role="user", content="Reply with: OK")],
        max_tokens=64,
        temperature=0.0,
        stream=False,
        test_id="protocol_auto_detect",
    )
    diagnostics: list[dict[str, Any]] = []

    for proto in candidates:
        adapter_cls = ADAPTER_CLASSES[proto]
        probe_req_copy = probe_req.model_copy(update={"test_id": f"protocol_probe_{proto.value}"})
        adapter = adapter_cls(config, client=client, raw_logger=raw_logger)
        try:
            resp = await adapter.complete(probe_req_copy)
        finally:
            if client is None:
                await adapter.aclose()

        matched = _matches_protocol_schema(proto, resp)
        diagnostics.append(
            {
                "protocol": proto.value,
                "http_status": resp.http_status,
                "matched": matched,
                "error": resp.error,
                "response_model": resp.response_model,
            }
        )
        if matched:
            return proto, diagnostics

    summary = "; ".join(
        f"{d['protocol']} -> HTTP {d['http_status']} ({d['error'] or 'schema mismatch'})"
        for d in diagnostics
    )
    raise RuntimeError(f"Failed to auto-detect a working LLM API protocol: {summary}")


async def create_adapter(
    config: AuditConfig,
    client: Optional[httpx.AsyncClient] = None,
    raw_logger: Optional[Callable[[dict[str, Any]], None]] = None,
) -> tuple[BaseAdapter, list[dict[str, Any]]]:
    """Instantiate the resolved protocol adapter (auto-detecting if config.protocol == AUTO)."""
    probe_logs: list[dict[str, Any]] = []
    proto = config.protocol
    if proto == ProtocolType.AUTO:
        proto, probe_logs = await detect_protocol(config, client=client, raw_logger=raw_logger)

    adapter_cls = ADAPTER_CLASSES[proto]
    return adapter_cls(config, client=client, raw_logger=raw_logger), probe_logs
