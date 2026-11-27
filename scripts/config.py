from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field

from scripts.models import ProfileType, ProtocolType

ALL_SUITES = ("forensics", "fingerprint", "tools", "coding", "reasoning", "context")
BUDGET_SAFE_SUITES = ("forensics", "fingerprint", "tools")

PROFILE_HEADERS: dict[ProfileType, dict[str, str]] = {
    ProfileType.RAW: {},
    ProfileType.CODEX: {
        "User-Agent": "codex_cli_rs/0.1.0 (Linux; x86_64)",
        "originator": "codex_cli_rs",
    },
    ProfileType.CLAUDE_CODE: {
        "User-Agent": "claude-cli/1.0.0 (external, cli)",
        "x-app": "cli",
        "anthropic-beta": "claude-code-20250219,interleaved-thinking-2025-05-14",
    },
}


def load_env_file(env_path: Optional[Path] = None) -> dict[str, str]:
    """Load key=value pairs from a .env file without external dependencies."""
    candidates: list[Path] = []
    if env_path is not None:
        candidates.append(env_path)
    else:
        candidates.append(Path.cwd() / ".env")
        candidates.append(Path(__file__).resolve().parent.parent / ".env")

    loaded: dict[str, str] = {}
    target = next((p for p in candidates if p.is_file()), None)
    if target is None:
        return loaded

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        loaded[key] = val
        os.environ.setdefault(key, val)
    return loaded


def parse_header_strings(raw_headers: list[str] | None, env_headers: str | None = None) -> dict[str, str]:
    """Parse header definitions from env string (JSON or semicolon-separated) and CLI flags."""
    result: dict[str, str] = {}
    if env_headers:
        text = env_headers.strip()
        if text.startswith("{"):
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                for k, v in parsed.items():
                    result[str(k).strip()] = str(v).strip()
        else:
            for item in text.split(";"):
                item = item.strip()
                if ":" in item:
                    k, v = item.split(":", 1)
                    result[k.strip()] = v.strip()

    for h in raw_headers or []:
        if ":" not in h:
            raise ValueError(f"Invalid header format {h!r}; expected 'Key: Value'")
        k, v = h.split(":", 1)
        result[k.strip()] = v.strip()
    return result


def mask_secret(value: str) -> str:
    """Redact API keys and tokens before writing logs or reports."""
    if not value:
        return value
    if value.lower().startswith("bearer "):
        token = value[7:].strip()
        return f"Bearer {mask_secret(token)}"
    if len(value) <= 10:
        return "***"
    return f"{value[:4]}...{value[-4:]}"


def redact_headers(headers: dict[str, str]) -> dict[str, str]:
    sensitive = {"authorization", "x-api-key", "x-goog-api-key", "api-key", "proxy-authorization"}
    out: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() in sensitive:
            out[k] = mask_secret(v)
        else:
            out[k] = v
    return out


def redact_url(url: str) -> str:
    return re.sub(r"([?&]key=)([^&]+)", lambda m: f"{m.group(1)}{mask_secret(m.group(2))}", url)


class AuditConfig(BaseModel):
    base_url: str
    api_key: str
    model: str
    protocol: ProtocolType = ProtocolType.AUTO
    profile: ProfileType = ProfileType.RAW
    headers: dict[str, str] = Field(default_factory=dict)
    budget_safe: bool = True
    full: bool = False
    max_context: Optional[int] = None
    suites: list[str] = Field(default_factory=list)
    timeout: float = 90.0
    concurrency: int = 4
    stream: bool = True
    output_dir: Path = Field(default_factory=lambda: Path("results"))
    hybrid_context_tokens: int = 22000
    expect_reasoning: Optional[bool] = None

    def effective_headers(self) -> dict[str, str]:
        merged = dict(PROFILE_HEADERS.get(self.profile, {}))
        merged.update(self.headers)
        return merged

    def resolved_suites(self) -> list[str]:
        if self.suites:
            invalid = [s for s in self.suites if s not in ALL_SUITES]
            if invalid:
                raise ValueError(f"Unknown suites: {', '.join(invalid)}. Valid: {', '.join(ALL_SUITES)}")
            return list(dict.fromkeys(self.suites))

        if self.full:
            return list(ALL_SUITES)

        selected = list(BUDGET_SAFE_SUITES)
        if self.max_context is not None and self.max_context > 0:
            selected.append("context")
        return selected

    def resolved_max_context(self) -> int:
        if self.max_context is not None and self.max_context > 0:
            return self.max_context
        if self.full:
            return 128000
        return 32000
