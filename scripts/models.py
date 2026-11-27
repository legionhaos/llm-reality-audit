from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class ProtocolType(str, Enum):
    AUTO = "auto"
    OPENAI_CHAT = "openai_chat"
    OPENAI_RESPONSES = "openai_responses"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"


class ProfileType(str, Enum):
    RAW = "raw"
    CODEX = "codex"
    CLAUDE_CODE = "claude-code"


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class RedFlagCode(str, Enum):
    HIDDEN_SYSTEM_PROMPT = "hidden_system_prompt"
    EFFORT_IGNORED = "effort_ignored"
    SUSPECTED_DEEPSEEK_SPOOF = "suspected_deepseek_spoof"
    HYBRID_ROUTING_DETECTED = "hybrid_routing_detected"
    FAKE_ENCRYPTED_REASONING = "fake_encrypted_reasoning"
    CJK_LEAKAGE = "cjk_leakage"
    TOOL_CALLS_BROKEN = "tool_calls_broken"
    CONTEXT_TRUNCATED = "context_truncated"
    SUSPECTED_FALLBACK = "suspected_fallback"


class VerdictType(str, Enum):
    GENUINE = "GENUINE / LIKELY AUTHENTIC"
    PROXY_MODIFIED = "MODIFIED / PROXY-WRAPPED"
    SUSPECTED_SPOOF = "HIGH PROBABILITY OF SPOOFING / DEGRADATION"
    INCONCLUSIVE = "INCONCLUSIVE / TRANSPORT ERRORS"


class ToolDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]
    strict: bool = True


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] | str = Field(default_factory=dict)
    raw_arguments: str = ""


class ToolResultMessage(BaseModel):
    call_id: str
    name: str
    content: str
    is_error: bool = False


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResultMessage] = Field(default_factory=list)
    raw_items: list[dict[str, Any]] = Field(default_factory=list)


class ReasoningConfig(BaseModel):
    effort: Optional[Literal["none", "minimal", "low", "medium", "high"]] = None
    budget_tokens: Optional[int] = None
    include_encrypted: bool = False


class AuditRequest(BaseModel):
    messages: list[ChatMessage]
    system_prompt: Optional[str] = None
    max_tokens: int = 1024
    temperature: Optional[float] = 0.0
    tools: list[ToolDefinition] = Field(default_factory=list)
    tool_choice: Optional[str] = None
    reasoning: Optional[ReasoningConfig] = None
    previous_response_id: Optional[str] = None
    extra_input_items: list[dict[str, Any]] = Field(default_factory=list)
    stream: bool = True
    test_id: str = ""


class UsageMetrics(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False


class NormalizedResponse(BaseModel):
    protocol: ProtocolType
    requested_model: str
    response_model: Optional[str] = None
    response_id: Optional[str] = None
    text: str = ""
    reasoning_text: str = ""
    reasoning_field_source: Optional[str] = None
    encrypted_reasoning: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: Optional[str] = None
    usage: UsageMetrics = Field(default_factory=UsageMetrics)
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    tokens_per_sec: float = 0.0
    ttft_estimated: bool = False
    http_status: int = 200
    error: Optional[str] = None
    raw_request: dict[str, Any] = Field(default_factory=dict)
    raw_response: Any = None
    raw_headers: dict[str, str] = Field(default_factory=dict)


class RedFlag(BaseModel):
    code: RedFlagCode
    severity: Severity
    suite: str
    test_name: str
    message: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class TestCaseResult(BaseModel):
    name: str
    status: Literal["pass", "fail", "warn", "skip", "error"]
    score: float
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)
    red_flags: list[RedFlag] = Field(default_factory=list)


class SuiteResult(BaseModel):
    suite_name: str
    status: Literal["pass", "warn", "fail", "skip", "error"]
    score: float
    tests: list[TestCaseResult] = Field(default_factory=list)
    red_flags: list[RedFlag] = Field(default_factory=list)
    summary: str = ""
    telemetry: dict[str, Any] = Field(default_factory=dict)


class AuditReport(BaseModel):
    timestamp: str
    target_url: str
    requested_model: str
    observed_models: list[str] = Field(default_factory=list)
    protocol: ProtocolType
    profile: ProfileType
    budget_safe: bool
    suites: list[SuiteResult] = Field(default_factory=list)
    red_flags: list[RedFlag] = Field(default_factory=list)
    verdict: VerdictType
    verdict_rationale: list[str] = Field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_reasoning_tokens: int = 0
    total_cached_tokens: int = 0
    median_ttft_ms: float = 0.0
    median_tps: float = 0.0
    total_requests: int = 0
    failed_requests: int = 0
    output_dir: str = ""
