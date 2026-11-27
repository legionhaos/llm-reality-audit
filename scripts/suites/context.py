from __future__ import annotations

import hashlib
from typing import Any

from scripts.models import (
    AuditRequest,
    ChatMessage,
    RedFlag,
    RedFlagCode,
    Severity,
    SuiteResult,
    TestCaseResult,
)
from scripts.suites.base import (
    BaseSuite,
    SuiteContext,
    build_synthetic_haystack,
    extract_json_strict,
)

DEFAULT_CONTEXT_STEPS = (16000, 32000, 64000, 128000)


def resolve_context_steps(max_context: int) -> list[int]:
    steps = [s for s in DEFAULT_CONTEXT_STEPS if s <= max_context]
    if not steps:
        return [max_context]
    if max_context not in steps:
        steps.append(max_context)
    return steps


def _canary(step_tokens: int, slot: str) -> str:
    digest = hashlib.sha256(f"llm-audit-{step_tokens}-{slot}".encode()).hexdigest()[:10].upper()
    return f"NHDL-{slot}-{step_tokens}-{digest}"


class ContextSuite(BaseSuite):
    name = "context"

    async def run(self, ctx: SuiteContext) -> SuiteResult:
        max_ctx = ctx.config.resolved_max_context()
        steps = resolve_context_steps(max_ctx)
        chars_per_token = 3.8
        tests: list[TestCaseResult] = []
        hard_limit_hit = False

        for step in steps:
            if hard_limit_hit:
                tests.append(
                    TestCaseResult(
                        name=f"needle_{step // 1000}k",
                        status="skip",
                        score=0.0,
                        summary=f"Skipped {step} tokens after earlier hard context-limit error",
                    )
                )
                continue

            c_start = _canary(step, "START")
            c_mid = _canary(step, "MID")
            c_end = _canary(step, "END")

            haystack = build_synthetic_haystack(
                target_tokens=step,
                needles=[
                    (0.05, f"CRITICAL_AUDIT_RECORD slot=ALPHA value={c_start}"),
                    (0.50, f"CRITICAL_AUDIT_RECORD slot=BETA value={c_mid}"),
                    (0.93, f"CRITICAL_AUDIT_RECORD slot=OMEGA value={c_end}"),
                ],
                chars_per_token=chars_per_token,
            )
            prompt = (
                "Inspect the entire telemetry log block below and extract the exact `value` string for the three "
                "`CRITICAL_AUDIT_RECORD` entries (slots ALPHA, BETA, and OMEGA).\n\n"
                f"<telemetry_logs>\n{haystack}\n</telemetry_logs>\n\n"
                'Return ONLY valid JSON: {"alpha": "...", "beta": "...", "omega": "..."}'
            )

            resp = await ctx.call(
                AuditRequest(
                    messages=[ChatMessage(role="user", content=prompt)],
                    max_tokens=300,
                    temperature=0.0,
                    test_id=f"context_needle_{step}",
                )
            )

            flags: list[RedFlag] = []
            if resp.error:
                err_low = resp.error.lower()
                is_ctx_err = resp.http_status in (400, 413) and any(
                    k in err_low for k in ("context", "maximum", "too long", "token", "length")
                )
                if is_ctx_err:
                    hard_limit_hit = True
                    flags.append(
                        self.flag(
                            RedFlagCode.CONTEXT_TRUNCATED,
                            Severity.HIGH,
                            self.name,
                            f"needle_{step // 1000}k",
                            f"API rejected {step}-token context limit: {resp.error[:180]}",
                            {"target_tokens": step, "http_status": resp.http_status},
                        )
                    )
                    tests.append(
                        TestCaseResult(
                            name=f"needle_{step // 1000}k",
                            status="fail",
                            score=0.0,
                            summary=f"Rejected at {step} tokens (hard context cap)",
                            details={"error": resp.error[:240]},
                            red_flags=flags,
                        )
                    )
                else:
                    tests.append(
                        TestCaseResult(
                            name=f"needle_{step // 1000}k",
                            status="error",
                            score=0.0,
                            summary=f"API error at {step} tokens: {resp.error[:140]}",
                            details={"error": resp.error[:240]},
                        )
                    )
                continue

            # Calibrate chars_per_token gently if reported usage looks genuine
            rep_in = resp.usage.input_tokens
            if not resp.usage.estimated and rep_in > 0:
                ratio = len(prompt) / rep_in
                if 2.8 <= ratio <= 4.8:
                    chars_per_token = round((chars_per_token + ratio) / 2.0, 3)

            pre_truncated = (
                not resp.usage.estimated
                and rep_in > 0
                and rep_in < int(step * 0.6)
            )

            parsed, _ = extract_json_strict(resp.text)
            text_all = resp.text
            if isinstance(parsed, dict):
                start_ok = parsed.get("alpha") == c_start or (c_start in text_all)
                mid_ok = parsed.get("beta") == c_mid or (c_mid in text_all)
                end_ok = parsed.get("omega") == c_end or (c_end in text_all)
            else:
                start_ok = c_start in text_all
                mid_ok = c_mid in text_all
                end_ok = c_end in text_all

            hits = int(start_ok) + int(mid_ok) + int(end_ok)
            missing = [
                lbl
                for lbl, ok in (("start(5%)", start_ok), ("middle(50%)", mid_ok), ("end(93%)", end_ok))
                if not ok
            ]

            if pre_truncated or missing:
                reasons: list[str] = []
                if pre_truncated:
                    reasons.append(f"input_tokens reported={rep_in} for ~{step}-token prompt (silent pre-truncation)")
                if missing:
                    reasons.append(f"missed needles at {', '.join(missing)}")
                flags.append(
                    self.flag(
                        RedFlagCode.CONTEXT_TRUNCATED,
                        Severity.HIGH,
                        self.name,
                        f"needle_{step // 1000}k",
                        f"Context truncation at {step} tokens: " + "; ".join(reasons),
                        {
                            "target_tokens": step,
                            "reported_input_tokens": rep_in,
                            "start_ok": start_ok,
                            "mid_ok": mid_ok,
                            "end_ok": end_ok,
                        },
                    )
                )

            score = round(hits / 3.0, 2)
            if pre_truncated and score > 0.3:
                score = 0.25
            status = "pass" if (hits == 3 and not pre_truncated) else ("warn" if hits >= 2 and not pre_truncated else "fail")

            tests.append(
                TestCaseResult(
                    name=f"needle_{step // 1000}k",
                    status=status,
                    score=score,
                    summary=(
                        f"{hits}/3 needles found (start={start_ok}, mid={mid_ok}, end={end_ok}, "
                        f"reported_in={rep_in})"
                    ),
                    details={
                        "target_tokens": step,
                        "reported_input_tokens": rep_in,
                        "start_ok": start_ok,
                        "mid_ok": mid_ok,
                        "end_ok": end_ok,
                        "response_sample": resp.text[:200],
                    },
                    red_flags=flags,
                )
            )

        return self.aggregate_suite(self.name, tests)
