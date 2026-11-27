from __future__ import annotations

import asyncio
import json
import pytest
import httpx

from scripts.adapters.anthropic import AnthropicAdapter
from scripts.adapters.detector import detect_protocol
from scripts.adapters.gemini import GeminiAdapter
from scripts.adapters.openai_chat import OpenAIChatAdapter
from scripts.adapters.openai_responses import OpenAIResponsesAdapter
from scripts.config import AuditConfig, redact_headers, redact_url
from scripts.models import (
    AuditRequest,
    ChatMessage,
    ProfileType,
    ProtocolType,
    ReasoningConfig,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
)


def _cfg(**kwargs) -> AuditConfig:
    defaults = {
        "base_url": "https://api.example.com/v1",
        "api_key": "sk-secret-1234567890abcd",
        "model": "gpt-5",
        "protocol": ProtocolType.AUTO,
        "profile": ProfileType.RAW,
    }
    defaults.update(kwargs)
    return AuditConfig(**defaults)


def test_secret_redaction():
    headers = {
        "Authorization": "Bearer sk-1234567890abcdef",
        "x-api-key": "ant-secret-key-9999",
        "User-Agent": "codex_cli_rs/0.1.0",
    }
    red = redact_headers(headers)
    assert "1234567890abcdef" not in red["Authorization"]
    assert red["Authorization"].startswith("Bearer sk-1")
    assert "secret-key" not in red["x-api-key"]
    assert red["User-Agent"] == "codex_cli_rs/0.1.0"
    assert "MYSECRETKEY1234" not in redact_url("https://host/v1beta/models/g:generateContent?key=MYSECRETKEY1234")


def test_endpoint_resolution():
    assert OpenAIChatAdapter(_cfg(base_url="https://api.example.com")).endpoint_url() == "https://api.example.com/v1/chat/completions"
    assert OpenAIChatAdapter(_cfg(base_url="https://api.example.com/v1")).endpoint_url() == "https://api.example.com/v1/chat/completions"
    assert OpenAIChatAdapter(_cfg(base_url="https://api.example.com/v1/chat/completions")).endpoint_url() == "https://api.example.com/v1/chat/completions"
    assert OpenAIResponsesAdapter(_cfg(base_url="https://api.example.com/v1")).endpoint_url() == "https://api.example.com/v1/responses"
    assert AnthropicAdapter(_cfg(base_url="https://api.example.com")).endpoint_url() == "https://api.example.com/v1/messages"
    assert GeminiAdapter(_cfg(base_url="https://generativelanguage.googleapis.com", model="gemini-2.5-pro")).endpoint_url(stream=False) == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
    )
    assert GeminiAdapter(_cfg(base_url="https://generativelanguage.googleapis.com/v1beta", model="gemini-2.5-pro")).endpoint_url(stream=True) == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    )


def test_openai_chat_stream_and_retry():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode())
        # First call rejects max_tokens -> adapter retries with max_completion_tokens
        if calls == 1 and "max_tokens" in body:
            return httpx.Response(400, json={"error": {"message": "Use max_completion_tokens instead of max_tokens"}})

        sse = (
            'data: {"id":"cmpl-1","model":"gpt-5-2026","choices":[{"delta":{"reasoning_content":"think "}}]}\n\n'
            'data: {"id":"cmpl-1","model":"gpt-5-2026","choices":[{"delta":{"content":"Hello"}}]}\n\n'
            'data: {"id":"cmpl-1","model":"gpt-5-2026","choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc1","function":{"name":"f","arguments":"{\\"a\\":"}}]}}]}\n\n'
            'data: {"id":"cmpl-1","model":"gpt-5-2026","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":12,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":4},"completion_tokens_details":{"reasoning_tokens":8}}}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            adapter = OpenAIChatAdapter(_cfg(stream=True), client=client)
            return await adapter.complete(
                AuditRequest(
                    messages=[ChatMessage(role="user", content="hi")],
                    max_tokens=100,
                    stream=True,
                )
            )

    resp = asyncio.run(_run())
    assert calls == 2
    assert resp.text == "Hello"
    assert resp.reasoning_text == "think "
    assert resp.reasoning_field_source == "reasoning_content"
    assert resp.usage.input_tokens == 12
    assert resp.usage.cached_tokens == 4
    assert resp.usage.reasoning_tokens == 8
    assert resp.tool_calls[0].arguments == {"a": 1}
    assert resp.ttft_estimated is False


def test_openai_responses_stream_and_encrypted_reasoning():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert body["include"] == ["reasoning.encrypted_content"]
        sse = (
            'event: response.reasoning_summary_text.delta\n'
            'data: {"type":"response.reasoning_summary_text.delta","delta":"Plan step"}\n\n'
            'event: response.output_text.delta\n'
            'data: {"type":"response.output_text.delta","delta":"READY"}\n\n'
            'event: response.completed\n'
            'data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-5","status":"completed","output":[{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Plan step"}],"encrypted_content":"gAAAAABfakeCipherBlob1234567890=="},{"type":"message","content":[{"type":"output_text","text":"READY"}]}],"usage":{"input_tokens":15,"output_tokens":30,"output_tokens_details":{"reasoning_tokens":18}}}}\n\n'
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            adapter = OpenAIResponsesAdapter(_cfg(protocol=ProtocolType.OPENAI_RESPONSES), client=client)
            return await adapter.complete(
                AuditRequest(
                    messages=[ChatMessage(role="user", content="hi")],
                    reasoning=ReasoningConfig(effort="high", include_encrypted=True),
                )
            )

    resp = asyncio.run(_run())
    assert resp.response_id == "resp_1"
    assert resp.text == "READY"
    assert resp.reasoning_text == "Plan step"
    assert resp.usage.reasoning_tokens == 18
    assert resp.encrypted_reasoning[0]["encrypted_content"] == "gAAAAABfakeCipherBlob1234567890=="


def test_anthropic_stream_thinking_and_tools():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "sk-secret-1234567890abcd"
        body = json.loads(request.content.decode())
        assert body["thinking"] == {"type": "enabled", "budget_tokens": 4096}
        assert body["max_tokens"] >= 5120
        assert "temperature" not in body
        sse = (
            'event: message_start\n'
            'data: {"type":"message_start","message":{"id":"msg_1","model":"claude-sonnet-4-5","usage":{"input_tokens":22,"cache_read_input_tokens":0}}}\n\n'
            'event: content_block_start\n'
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n\n'
            'event: content_block_delta\n'
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"deep thought"}}\n\n'
            'event: content_block_start\n'
            'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"ping","input":{}}}\n\n'
            'event: content_block_delta\n'
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"host\\":\\"1.1.1.1\\"}"}}\n\n'
            'event: message_delta\n'
            'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":45}}\n\n'
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            adapter = AnthropicAdapter(_cfg(model="claude-sonnet-4-5", protocol=ProtocolType.ANTHROPIC), client=client)
            return await adapter.complete(
                AuditRequest(
                    messages=[ChatMessage(role="user", content="ping")],
                    reasoning=ReasoningConfig(effort="high"),
                    tools=[ToolDefinition(name="ping", description="ping", parameters={"type": "object"})],
                )
            )

    resp = asyncio.run(_run())
    assert resp.response_model == "claude-sonnet-4-5"
    assert resp.reasoning_text == "deep thought"
    assert resp.tool_calls[0].name == "ping"
    assert resp.tool_calls[0].arguments == {"host": "1.1.1.1"}
    assert resp.usage.output_tokens == 45


def test_gemini_stream_and_schema_sanitization():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "sk-secret-1234567890abcd"
        body = json.loads(request.content.decode())
        decl = body["tools"][0]["functionDeclarations"][0]
        assert "additionalProperties" not in decl["parameters"]
        assert body["generationConfig"]["thinkingConfig"]["thinkingBudget"] == 4096
        sse = (
            'data: {"modelVersion":"gemini-2.5-pro","candidates":[{"content":{"parts":[{"thought":true,"text":"hmm"},{"text":"Done"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":14,"candidatesTokenCount":10,"thoughtsTokenCount":25,"totalTokenCount":49}}\n\n'
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            adapter = GeminiAdapter(_cfg(model="gemini-2.5-pro", protocol=ProtocolType.GEMINI), client=client)
            return await adapter.complete(
                AuditRequest(
                    messages=[
                        ChatMessage(role="user", content="run"),
                        ChatMessage(role="tool", tool_results=[ToolResultMessage(call_id="c1", name="fn", content='{"ok":1}')]),
                    ],
                    reasoning=ReasoningConfig(effort="high"),
                    tools=[
                        ToolDefinition(
                            name="fn",
                            description="d",
                            parameters={"type": "object", "additionalProperties": False, "properties": {}},
                        )
                    ],
                )
            )

    resp = asyncio.run(_run())
    assert resp.text == "Done"
    assert resp.reasoning_text == "hmm"
    assert resp.usage.reasoning_tokens == 25


def test_protocol_auto_detection():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/responses"):
            return httpx.Response(404, json={"error": "not found"})
        if request.url.path.endswith("/v1/messages"):
            return httpx.Response(
                200,
                json={
                    "id": "msg_99",
                    "type": "message",
                    "model": "claude-sonnet-4-5",
                    "content": [{"type": "text", "text": "OK"}],
                    "usage": {"input_tokens": 10, "output_tokens": 2},
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await detect_protocol(_cfg(model="claude-sonnet-4-5"), client=client)

    proto, logs = asyncio.run(_run())
    assert proto == ProtocolType.ANTHROPIC
    assert any(d["matched"] and d["protocol"] == "anthropic" for d in logs)


def test_stream_content_type_returning_raw_json_and_placeholder_filter():
    def raw_json_sse_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            json={
                "id": "resp_raw_1",
                "model": "gpt-6.1-sol",
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "hi"}]}],
                "usage": {"input_tokens": 100, "output_tokens": 5},
            },
        )

    def placeholder_sse_handler(request: httpx.Request) -> httpx.Response:
        sse = (
            'event: response.output_text.delta\n'
            'data: {"type":"response.output_text.delta","delta":" ","sub2api_placeholder":true}\n\n'
            'event: response.output_text.delta\n'
            'data: {"type":"response.output_text.delta","delta":"REAL"}\n\n'
            'event: response.completed\n'
            'data: {"type":"response.completed","response":{"id":"resp_p","model":"gpt-6.1-sol","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"REAL"}]}],"usage":{"input_tokens":10,"output_tokens":2}}}\n\n'
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(raw_json_sse_handler)) as c1:
            r1 = await OpenAIResponsesAdapter(_cfg(model="gpt-6.1-sol", protocol=ProtocolType.OPENAI_RESPONSES, stream=True), client=c1).complete(
                AuditRequest(messages=[ChatMessage(role="user", content="hi")], stream=True)
            )
        async with httpx.AsyncClient(transport=httpx.MockTransport(placeholder_sse_handler)) as c2:
            r2 = await OpenAIResponsesAdapter(_cfg(model="gpt-6.1-sol", protocol=ProtocolType.OPENAI_RESPONSES, stream=True), client=c2).complete(
                AuditRequest(messages=[ChatMessage(role="user", content="hi")], stream=True)
            )
        return r1, r2

    r1, r2 = asyncio.run(_run())
    assert r1.text == "hi"
    assert r1.usage.input_tokens == 100
    assert r2.text == "REAL"
    assert r2.ttft_estimated is False


def test_responses_sse_failed_event_sets_error():
    def failed_sse_handler(request: httpx.Request) -> httpx.Response:
        sse = (
            'event: response.failed\n'
            'data: {"type":"response.failed","response":{"id":"resp_err","model":"gpt-6.1-sol","status":"failed","error":{"code":"invalid_encrypted_content","message":"Encrypted content could not be decrypted"}}}\n\n'
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(failed_sse_handler)) as c:
            return await OpenAIResponsesAdapter(_cfg(model="gpt-6.1-sol", protocol=ProtocolType.OPENAI_RESPONSES, stream=True), client=c).complete(
                AuditRequest(messages=[ChatMessage(role="user", content="hi")], stream=True)
            )

    r = asyncio.run(_run())
    assert r.http_status == 200
    assert r.error is not None
    assert "invalid_encrypted_content" in r.error
