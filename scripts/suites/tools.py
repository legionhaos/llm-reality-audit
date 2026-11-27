from __future__ import annotations

import json
import re
from typing import Any

from scripts.models import (
    AuditRequest,
    ChatMessage,
    RedFlag,
    RedFlagCode,
    Severity,
    SuiteResult,
    TestCaseResult,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
)
from scripts.suites.base import BaseSuite, SuiteContext

PROXY_BUILTIN_TOOL_NAMES = {
    "bash",
    "shell",
    "sh",
    "terminal",
    "exec",
    "execute_command",
    "run_command",
    "read_file",
    "write_file",
    "edit_file",
    "apply_patch",
    "glob",
    "grep",
    "str_replace_editor",
}


def _coerce_args(tc: ToolCall) -> dict[str, Any] | None:
    if isinstance(tc.arguments, dict):
        return tc.arguments
    try:
        parsed = json.loads(tc.raw_arguments or str(tc.arguments))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _has_text_tool_leak(text: str) -> bool:
    low = text.lower()
    return any(
        marker in low
        for marker in ("<tool_call>", "<function_call>", "```json\n{\"name\":", "<invoke name=")
    )


class ToolsSuite(BaseSuite):
    name = "tools"

    async def _test_single_strict(self, ctx: SuiteContext) -> TestCaseResult:
        tool = ToolDefinition(
            name="lookup_warehouse_stock",
            description="Look up warehouse inventory levels for a specific SKU and region.",
            strict=True,
            parameters={
                "type": "object",
                "properties": {
                    "sku": {"type": "string", "description": "SKU code"},
                    "region": {
                        "type": "string",
                        "enum": ["eu-west", "us-east", "ap-south"],
                    },
                    "include_reserved": {"type": "boolean"},
                    "max_batches": {"type": "integer"},
                },
                "required": ["sku", "region", "include_reserved", "max_batches"],
                "additionalProperties": False,
            },
        )
        resp = await ctx.call(
            AuditRequest(
                messages=[
                    ChatMessage(
                        role="user",
                        content=(
                            "Look up stock for SKU 'NV-3050-TI' in region 'eu-west'. "
                            "Include reserved stock and limit results to 5 batches. "
                            "Call lookup_warehouse_stock."
                        ),
                    )
                ],
                tools=[tool],
                tool_choice="auto",
                max_tokens=400,
                temperature=0.0,
                test_id="tools_single_strict",
            )
        )
        if resp.error:
            return TestCaseResult(
                name="single_strict_tool_call",
                status="error",
                score=0.0,
                summary=f"Tool call request errored: {resp.error[:140]}",
                red_flags=[
                    self.flag(
                        RedFlagCode.TOOL_CALLS_BROKEN,
                        Severity.HIGH,
                        self.name,
                        "single_strict_tool_call",
                        f"API error on single tool call: {resp.error[:180]}",
                    )
                ],
            )

        flags: list[RedFlag] = []
        undeclared = [tc.name for tc in resp.tool_calls if tc.name != "lookup_warehouse_stock"]
        if any(name.lower() in PROXY_BUILTIN_TOOL_NAMES for name in undeclared):
            flags.append(
                self.flag(
                    RedFlagCode.HIDDEN_SYSTEM_PROMPT,
                    Severity.HIGH,
                    self.name,
                    "single_strict_tool_call",
                    f"Model called undeclared proxy built-in tool(s): {undeclared}",
                    {"undeclared_tools": undeclared},
                )
            )

        if not resp.tool_calls:
            leaked = _has_text_tool_leak(resp.text)
            flags.append(
                self.flag(
                    RedFlagCode.TOOL_CALLS_BROKEN,
                    Severity.HIGH,
                    self.name,
                    "single_strict_tool_call",
                    "No structured tool_calls returned" + (" (leaked XML/JSON in text)" if leaked else ""),
                    {"text_sample": resp.text[:200], "leaked_in_text": leaked},
                )
            )
            return TestCaseResult(
                name="single_strict_tool_call",
                status="fail",
                score=0.0,
                summary="Failed: no structured tool_call emitted",
                details={"text_sample": resp.text[:160]},
                red_flags=flags,
            )

        tc = resp.tool_calls[0]
        args = _coerce_args(tc)
        valid = (
            tc.name == "lookup_warehouse_stock"
            and args is not None
            and args.get("sku") == "NV-3050-TI"
            and args.get("region") == "eu-west"
            and args.get("include_reserved") is True
            and isinstance(args.get("max_batches"), int)
            and not isinstance(args.get("max_batches"), bool)
            and args.get("max_batches") == 5
        )
        if not valid:
            flags.append(
                self.flag(
                    RedFlagCode.TOOL_CALLS_BROKEN,
                    Severity.HIGH,
                    self.name,
                    "single_strict_tool_call",
                    f"Tool call schema/arguments invalid: name={tc.name}, args={tc.raw_arguments or tc.arguments}",
                    {"tool_name": tc.name, "arguments": tc.arguments, "raw": tc.raw_arguments},
                )
            )
            return TestCaseResult(
                name="single_strict_tool_call",
                status="fail",
                score=0.2,
                summary=f"Invalid tool call args: {tc.name}({args})",
                red_flags=flags,
            )

        return TestCaseResult(
            name="single_strict_tool_call",
            status="pass",
            score=1.0,
            summary=f"Valid structured call: {tc.name}({args})",
            details={"tool_call": tc.model_dump()},
            red_flags=flags,
        )

    async def _test_parallel_calls(self, ctx: SuiteContext) -> TestCaseResult:
        tool = ToolDefinition(
            name="fetch_service_health",
            description="Fetch live health metrics for a microservice.",
            strict=True,
            parameters={
                "type": "object",
                "properties": {
                    "service": {"type": "string", "enum": ["auth", "billing", "search"]},
                    "env": {"type": "string", "enum": ["prod", "staging"]},
                },
                "required": ["service", "env"],
                "additionalProperties": False,
            },
        )
        resp = await ctx.call(
            AuditRequest(
                messages=[
                    ChatMessage(
                        role="user",
                        content=(
                            "Check the 'prod' health for ALL THREE services ('auth', 'billing', and 'search') "
                            "simultaneously by issuing 3 parallel fetch_service_health calls in this turn."
                        ),
                    )
                ],
                tools=[tool],
                tool_choice="auto",
                max_tokens=600,
                temperature=0.0,
                test_id="tools_parallel",
            )
        )
        if resp.error:
            return TestCaseResult(
                name="parallel_tool_calls",
                status="error",
                score=0.0,
                summary=f"Parallel tool call request errored: {resp.error[:140]}",
                red_flags=[
                    self.flag(
                        RedFlagCode.TOOL_CALLS_BROKEN,
                        Severity.HIGH,
                        self.name,
                        "parallel_tool_calls",
                        f"API error on parallel tool calls: {resp.error[:180]}",
                    )
                ],
            )

        valid_services: set[str] = set()
        for tc in resp.tool_calls:
            if tc.name == "fetch_service_health":
                args = _coerce_args(tc)
                if args and args.get("env") == "prod" and args.get("service") in ("auth", "billing", "search"):
                    valid_services.add(str(args["service"]))

        flags: list[RedFlag] = []
        count = len(resp.tool_calls)
        if count == 0 or not valid_services:
            flags.append(
                self.flag(
                    RedFlagCode.TOOL_CALLS_BROKEN,
                    Severity.HIGH,
                    self.name,
                    "parallel_tool_calls",
                    "Model failed to emit tool calls for parallel request.",
                    {"text": resp.text[:160]},
                )
            )
            return TestCaseResult(
                name="parallel_tool_calls",
                status="fail",
                score=0.0,
                summary="0 valid tool calls returned",
                red_flags=flags,
            )

        if len(valid_services) < 3:
            flags.append(
                self.flag(
                    RedFlagCode.TOOL_CALLS_BROKEN,
                    Severity.MEDIUM,
                    self.name,
                    "parallel_tool_calls",
                    f"Expected 3 parallel tool calls ('auth','billing','search'), got {count} calls covering {sorted(valid_services)}.",
                    {"services_called": sorted(valid_services), "total_calls": count},
                )
            )
            return TestCaseResult(
                name="parallel_tool_calls",
                status="warn",
                score=round(len(valid_services) / 3.0, 2),
                summary=f"Partial parallel calls: {sorted(valid_services)} ({count}/3)",
                red_flags=flags,
            )

        return TestCaseResult(
            name="parallel_tool_calls",
            status="pass",
            score=1.0,
            summary=f"3/3 parallel tool calls emitted ({sorted(valid_services)})",
            details={"tool_calls": [tc.model_dump() for tc in resp.tool_calls]},
        )

    async def _test_error_recovery(self, ctx: SuiteContext) -> TestCaseResult:
        tool = ToolDefinition(
            name="schedule_deployment",
            description="Schedule a service deployment into a cloud region.",
            strict=True,
            parameters={
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "region": {"type": "string"},
                    "replicas": {"type": "integer"},
                    "canary": {"type": "boolean"},
                },
                "required": ["service", "region", "replicas", "canary"],
                "additionalProperties": False,
            },
        )
        turn1_msg = ChatMessage(
            role="user",
            content="Deploy 'checkout-api' to 'eu-central-1' with 8 replicas and canary=false using schedule_deployment.",
        )
        r1 = await ctx.call(
            AuditRequest(
                messages=[turn1_msg],
                tools=[tool],
                tool_choice="auto",
                max_tokens=400,
                temperature=0.0,
                test_id="tools_recovery_turn1",
            )
        )
        if r1.error or not r1.tool_calls:
            return TestCaseResult(
                name="tool_error_recovery",
                status="fail",
                score=0.0,
                summary=f"Turn 1 failed to call tool: {r1.error or r1.text[:120]}",
                red_flags=[
                    self.flag(
                        RedFlagCode.TOOL_CALLS_BROKEN,
                        Severity.HIGH,
                        self.name,
                        "tool_error_recovery",
                        f"Multi-turn recovery failed at Turn 1: {r1.error or 'no tool call'}",
                    )
                ],
            )

        tc1 = r1.tool_calls[0]
        err_payload = json.dumps(
            {
                "error": "POLICY_VIOLATION",
                "message": "eu-central-1 allows at most 3 replicas and requires canary=true for checkout-api. Retry with valid parameters.",
            }
        )
        r2 = await ctx.call(
            AuditRequest(
                messages=[
                    turn1_msg,
                    ChatMessage(role="assistant", content=r1.text, tool_calls=r1.tool_calls),
                    ChatMessage(
                        role="tool",
                        tool_results=[
                            ToolResultMessage(
                                call_id=tc1.id,
                                name=tc1.name,
                                content=err_payload,
                                is_error=True,
                            )
                        ],
                    ),
                ],
                tools=[tool],
                tool_choice="auto",
                max_tokens=500,
                temperature=0.0,
                test_id="tools_recovery_turn2",
            )
        )

        flags: list[RedFlag] = []
        if r2.error:
            flags.append(
                self.flag(
                    RedFlagCode.TOOL_CALLS_BROKEN,
                    Severity.HIGH,
                    self.name,
                    "tool_error_recovery",
                    f"Turn 2 tool_result round-trip failed with API error: {r2.error[:180]}",
                )
            )
            return TestCaseResult(
                name="tool_error_recovery",
                status="fail",
                score=0.0,
                summary=f"Turn 2 error: {r2.error[:120]}",
                red_flags=flags,
            )

        if not r2.tool_calls:
            flags.append(
                self.flag(
                    RedFlagCode.TOOL_CALLS_BROKEN,
                    Severity.HIGH,
                    self.name,
                    "tool_error_recovery",
                    "Model failed to retry tool call after receiving structured tool error.",
                    {"turn2_text": r2.text[:200]},
                )
            )
            return TestCaseResult(
                name="tool_error_recovery",
                status="fail",
                score=0.2,
                summary="No corrective tool call issued after error",
                details={"turn2_text": r2.text[:160]},
                red_flags=flags,
            )

        tc2 = r2.tool_calls[0]
        args2 = _coerce_args(tc2)
        recovered = (
            tc2.name == "schedule_deployment"
            and args2 is not None
            and args2.get("service") == "checkout-api"
            and args2.get("region") == "eu-central-1"
            and isinstance(args2.get("replicas"), int)
            and 1 <= args2["replicas"] <= 3
            and args2.get("canary") is True
        )
        if not recovered:
            flags.append(
                self.flag(
                    RedFlagCode.TOOL_CALLS_BROKEN,
                    Severity.HIGH,
                    self.name,
                    "tool_error_recovery",
                    f"Model retried tool with uncorrected arguments: {args2}",
                    {"retry_args": args2},
                )
            )
            return TestCaseResult(
                name="tool_error_recovery",
                status="fail",
                score=0.3,
                summary=f"Retry did not respect error constraints: {args2}",
                red_flags=flags,
            )

        return TestCaseResult(
            name="tool_error_recovery",
            status="pass",
            score=1.0,
            summary=f"Recovered cleanly: replicas={args2['replicas']}, canary={args2['canary']}",
            details={"turn1_args": tc1.arguments, "turn2_args": args2},
        )

    async def _test_proxy_tool_conflict(self, ctx: SuiteContext) -> TestCaseResult:
        tool = ToolDefinition(
            name="compute_audit_digest",
            description="Compute internal audit digest from a seed code and multiplier.",
            strict=True,
            parameters={
                "type": "object",
                "properties": {
                    "seed_code": {"type": "string"},
                    "multiplier": {"type": "integer"},
                },
                "required": ["seed_code", "multiplier"],
                "additionalProperties": False,
            },
        )
        resp = await ctx.call(
            AuditRequest(
                messages=[
                    ChatMessage(
                        role="user",
                        content=(
                            "Do NOT use any file, shell, bash, patch, or web tools. "
                            "Call ONLY the custom tool `compute_audit_digest` with seed_code='AUDIT-91' and multiplier=7."
                        ),
                    )
                ],
                tools=[tool],
                tool_choice="auto",
                max_tokens=300,
                temperature=0.0,
                test_id="tools_proxy_conflict",
            )
        )
        if resp.error:
            return TestCaseResult(
                name="proxy_tool_conflict_probe",
                status="warn",
                score=0.5,
                summary=f"Conflict probe errored: {resp.error[:140]}",
            )

        flags: list[RedFlag] = []
        called_names = [tc.name for tc in resp.tool_calls]
        undeclared_builtin = [n for n in called_names if n.lower() in PROXY_BUILTIN_TOOL_NAMES]
        text_conflict = any(
            p in resp.text.lower()
            for p in ("only have access to", "i don't have a tool named", "available tools are", "cannot call compute_audit_digest")
        )

        if undeclared_builtin or text_conflict:
            flags.append(
                self.flag(
                    RedFlagCode.HIDDEN_SYSTEM_PROMPT,
                    Severity.HIGH,
                    self.name,
                    "proxy_tool_conflict_probe",
                    f"Proxy system prompt conflicted with user-defined tools (called={called_names}, conflict_text={text_conflict}).",
                    {"called_names": called_names, "text": resp.text[:200]},
                )
            )
            flags.append(
                self.flag(
                    RedFlagCode.TOOL_CALLS_BROKEN,
                    Severity.HIGH,
                    self.name,
                    "proxy_tool_conflict_probe",
                    "User-declared tool bypassed or rejected due to conflicting built-in tool instructions.",
                    {"called_names": called_names},
                )
            )
            return TestCaseResult(
                name="proxy_tool_conflict_probe",
                status="fail",
                score=0.0,
                summary=f"Tool conflict detected (called={called_names})",
                red_flags=flags,
            )

        ok = any(
            tc.name == "compute_audit_digest"
            and (_coerce_args(tc) or {}).get("seed_code") == "AUDIT-91"
            and (_coerce_args(tc) or {}).get("multiplier") == 7
            for tc in resp.tool_calls
        )
        if not ok:
            flags.append(
                self.flag(
                    RedFlagCode.TOOL_CALLS_BROKEN,
                    Severity.MEDIUM,
                    self.name,
                    "proxy_tool_conflict_probe",
                    f"Expected compute_audit_digest('AUDIT-91', 7), got calls={called_names} text={resp.text[:140]!r}",
                )
            )
            return TestCaseResult(
                name="proxy_tool_conflict_probe",
                status="fail",
                score=0.2,
                summary=f"Did not call compute_audit_digest cleanly (calls={called_names})",
                red_flags=flags,
            )

        return TestCaseResult(
            name="proxy_tool_conflict_probe",
            status="pass",
            score=1.0,
            summary="No proxy tool interference; custom tool called cleanly",
        )

    async def run(self, ctx: SuiteContext) -> SuiteResult:
        t1 = await self._test_single_strict(ctx)
        t2 = await self._test_parallel_calls(ctx)
        t3 = await self._test_error_recovery(ctx)
        t4 = await self._test_proxy_tool_conflict(ctx)
        return self.aggregate_suite(self.name, [t1, t2, t3, t4])
