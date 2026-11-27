from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Optional

from scripts.adapters.base import BaseAdapter
from scripts.config import AuditConfig
from scripts.models import (
    AuditRequest,
    NormalizedResponse,
    RedFlag,
    RedFlagCode,
    Severity,
    SuiteResult,
    TestCaseResult,
)

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]+")

DOWNGRADE_MARKERS = ("-mini", "-nano", "-lite", "-flash", "-haiku", "-tiny", "-small", "8b", "7b")

VENDOR_FAMILIES: dict[str, tuple[str, ...]] = {
    "openai": ("gpt", "o1", "o3", "o4", "codex", "chatgpt"),
    "anthropic": ("claude", "sonnet", "opus", "haiku"),
    "google": ("gemini",),
    "deepseek": ("deepseek",),
    "qwen": ("qwen", "qwq"),
    "meta": ("llama",),
    "zhipu": ("glm",),
    "moonshot": ("kimi", "moonshot"),
}


def detect_cjk(text: str) -> list[str]:
    """Return all CJK character sequences found in text."""
    if not text:
        return []
    return CJK_RE.findall(text)


def detect_family(model_name: str) -> Optional[str]:
    low = model_name.lower()
    for fam, markers in VENDOR_FAMILIES.items():
        if any(m in low for m in markers):
            return fam
    return None


def strip_model_prefix(model_name: str) -> str:
    low = model_name.strip().lower()
    for prefix in ("models/", "openai/", "anthropic/", "google/", "deepseek/", "qwen/"):
        if low.startswith(prefix):
            low = low[len(prefix):]
    return low


def model_matches(requested: str, observed: Optional[str]) -> tuple[bool, str]:
    """Check whether observed response.model matches requested model without silent downgrade or vendor swap."""
    if not observed:
        return True, "No model identifier returned in response"

    req = strip_model_prefix(requested)
    obs = strip_model_prefix(observed)

    if req == obs:
        return True, "Exact model match"

    req_fam = detect_family(req)
    obs_fam = detect_family(obs)
    if req_fam and obs_fam and req_fam != obs_fam:
        return False, f"Vendor family mismatch: requested {req_fam} ({req}), observed {obs_fam} ({obs})"

    for marker in DOWNGRADE_MARKERS:
        if marker in obs and marker not in req:
            return False, f"Tier downgrade suspected: requested '{req}', observed '{obs}'"

    if obs.startswith(req):
        suffix = obs[len(req):]
        # Snapshot date/build suffixes like -20250929, -2024-11-20, -2026-01, -001, -preview-03-25, :free are normal
        if re.fullmatch(
            r"[-:@.](?:\d{3,8}|\d{4}-\d{2}(?:-\d{2})?|latest|preview[\w.-]*|exp[\w.-]*|free)",
            suffix,
        ):
            return True, f"Model snapshot match ({obs})"

    # Allow provider adding/removing dash in date or minor version normalization if same family & core tokens
    req_core = re.sub(r"-\d{4}(?:-?\d{2}){1,2}$", "", req)
    obs_core = re.sub(r"-\d{4}(?:-?\d{2}){1,2}$", "", obs)
    if req_core == obs_core:
        return True, f"Core model match ({obs})"

    return False, f"Model identifier differs: requested '{req}', observed '{obs}'"


def extract_json_strict(text: str) -> tuple[Any, bool]:
    """Return (parsed_obj, was_strict_raw_json). Supports fallback extraction from markdown fences."""
    stripped = text.strip()
    try:
        return json.loads(stripped), True
    except Exception:
        pass

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", stripped, re.IGNORECASE)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip()), False
        except Exception:
            pass

    start_obj = stripped.find("{")
    end_obj = stripped.rfind("}")
    if start_obj != -1 and end_obj > start_obj:
        try:
            return json.loads(stripped[start_obj : end_obj + 1]), False
        except Exception:
            pass

    start_arr = stripped.find("[")
    end_arr = stripped.rfind("]")
    if start_arr != -1 and end_arr > start_arr:
        try:
            return json.loads(stripped[start_arr : end_arr + 1]), False
        except Exception:
            pass

    return None, False


def extract_python_code(text: str) -> str:
    """Extract Python source code from markdown fences or raw output."""
    blocks = re.findall(r"```(?:python|py)?\s*\n([\s\S]*?)```", text, re.IGNORECASE)
    if blocks:
        # Return the longest code block if explanation included snippets
        return max(blocks, key=len).strip() + "\n"
    return text.strip() + "\n"


def build_synthetic_haystack(
    target_tokens: int,
    needles: list[tuple[float, str]],
    chars_per_token: float = 3.8,
) -> str:
    """Build deterministic high-entropy synthetic telemetry logs with embedded needles at target fractional depths."""
    target_chars = max(1000, int(target_tokens * chars_per_token))
    sorted_needles = sorted(needles, key=lambda x: x[0])
    needle_positions = [(int(target_chars * max(0.0, min(1.0, depth))), txt) for depth, txt in sorted_needles]

    chunks: list[str] = []
    current_chars = 0
    needle_idx = 0
    seq = 10000

    services = ("auth-gw", "ledger-core", "edge-proxy", "cache-shard", "ingest-worker", "quota-ctrl")
    regions = ("eu-west-1", "us-east-2", "ap-south-1", "eu-central-1")

    while current_chars < target_chars or needle_idx < len(needle_positions):
        while needle_idx < len(needle_positions) and current_chars >= needle_positions[needle_idx][0]:
            note = needle_positions[needle_idx][1] + "\n"
            chunks.append(note)
            current_chars += len(note)
            needle_idx += 1

        if current_chars >= target_chars and needle_idx >= len(needle_positions):
            break

        svc = services[seq % len(services)]
        reg = regions[(seq // 3) % len(regions)]
        h_val = ((seq * 2654435761) & 0xFFFFFFFF)
        line = (
            f"2026-11-27T12:{(seq // 60) % 60:02d}:{seq % 60:02d}Z "
            f"seq={seq} svc={svc} region={reg} shard={(seq % 17):02d} "
            f"latency_ms={(seq * 13) % 240 + 12} crc={h_val:08x} "
            f'msg="processed batch={(seq * 7) % 997} status=OK"\n'
        )
        chunks.append(line)
        current_chars += len(line)
        seq += 1

    return "".join(chunks)


class SuiteContext:
    def __init__(self, config: AuditConfig, adapter: BaseAdapter) -> None:
        self.config = config
        self.adapter = adapter
        self.responses: list[NormalizedResponse] = []

    async def call(self, request: AuditRequest) -> NormalizedResponse:
        resp = await self.adapter.complete(request)
        self.responses.append(resp)
        return resp


class BaseSuite(ABC):
    name: str

    @abstractmethod
    async def run(self, ctx: SuiteContext) -> SuiteResult:
        raise NotImplementedError

    @staticmethod
    def aggregate_suite(
        suite_name: str,
        tests: list[TestCaseResult],
        telemetry: dict[str, Any] | None = None,
    ) -> SuiteResult:
        flags: list[RedFlag] = []
        for t in tests:
            flags.extend(t.red_flags)

        scored = [t for t in tests if t.status != "skip"]
        if not scored:
            return SuiteResult(
                suite_name=suite_name,
                status="skip",
                score=100.0,
                tests=tests,
                red_flags=flags,
                summary="All tests skipped",
                telemetry=telemetry or {},
            )

        avg_score = round((sum(t.score for t in scored) / len(scored)) * 100.0, 1)
        has_critical = any(f.severity == Severity.CRITICAL for f in flags)
        has_fail = any(t.status in ("fail", "error") for t in scored)
        has_warn = any(t.status == "warn" for t in scored)

        if has_critical or avg_score < 50.0:
            status = "fail"
        elif has_fail or flags or has_warn:
            status = "warn" if avg_score >= 60.0 and not has_critical else "fail"
        else:
            status = "pass"

        passed = sum(1 for t in scored if t.status == "pass")
        summary = f"{passed}/{len(scored)} checks passed (score {avg_score}/100, {len(flags)} red flags)"
        return SuiteResult(
            suite_name=suite_name,
            status=status,
            score=avg_score,
            tests=tests,
            red_flags=flags,
            summary=summary,
            telemetry=telemetry or {},
        )

    @staticmethod
    def flag(
        code: RedFlagCode,
        severity: Severity,
        suite: str,
        test_name: str,
        message: str,
        evidence: dict[str, Any] | None = None,
    ) -> RedFlag:
        return RedFlag(
            code=code,
            severity=severity,
            suite=suite,
            test_name=test_name,
            message=message,
            evidence=evidence or {},
        )
