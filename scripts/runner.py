from __future__ import annotations

import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from scripts.adapters.detector import create_adapter
from scripts.config import AuditConfig, redact_url
from scripts.models import (
    AuditReport,
    RedFlag,
    RedFlagCode,
    Severity,
    SuiteResult,
    VerdictType,
)
from scripts.suites.base import BaseSuite, SuiteContext
from scripts.suites.coding import CodingSuite
from scripts.suites.context import ContextSuite
from scripts.suites.fingerprint import FingerprintSuite
from scripts.suites.forensics import ForensicsSuite
from scripts.suites.reasoning import ReasoningSuite
from scripts.suites.tools import ToolsSuite

SUITE_REGISTRY: dict[str, type[BaseSuite]] = {
    "forensics": ForensicsSuite,
    "fingerprint": FingerprintSuite,
    "tools": ToolsSuite,
    "coding": CodingSuite,
    "reasoning": ReasoningSuite,
    "context": ContextSuite,
}


def sanitize_model_dirname(model: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", model.strip())
    return cleaned.strip("._-") or "unknown_model"


def compute_verdict(
    suites: list[SuiteResult],
    red_flags: list[RedFlag],
    total_requests: int,
    failed_requests: int,
) -> tuple[VerdictType, list[str]]:
    rationale: list[str] = []
    critical_flags = [f for f in red_flags if f.severity == Severity.CRITICAL]
    high_flags = [f for f in red_flags if f.severity == Severity.HIGH]
    medium_flags = [f for f in red_flags if f.severity == Severity.MEDIUM]

    if total_requests > 0 and failed_requests == total_requests and not critical_flags:
        return (
            VerdictType.INCONCLUSIVE,
            [f"All {total_requests} API requests failed due to transport or HTTP errors."],
        )

    if total_requests > 0 and (failed_requests / total_requests) > 0.6 and not critical_flags and not high_flags:
        return (
            VerdictType.INCONCLUSIVE,
            [f"High API error rate ({failed_requests}/{total_requests} requests failed); audit inconclusive."],
        )

    spoof_codes = {
        RedFlagCode.SUSPECTED_DEEPSEEK_SPOOF,
        RedFlagCode.HYBRID_ROUTING_DETECTED,
        RedFlagCode.FAKE_ENCRYPTED_REASONING,
    }
    has_spoof_flag = any(f.code in spoof_codes for f in red_flags)

    scored_capability = [
        s.score for s in suites if s.suite_name in ("coding", "reasoning") and s.status != "skip"
    ]
    low_capability = bool(scored_capability) and (sum(scored_capability) / len(scored_capability) < 55.0)

    if critical_flags or has_spoof_flag or len(high_flags) >= 2 or (
        any(f.code == RedFlagCode.CJK_LEAKAGE for f in red_flags) and low_capability
    ):
        for f in critical_flags or high_flags:
            rationale.append(f"[{f.severity.value.upper()}] {f.code.value}: {f.message}")
        if low_capability:
            rationale.append("Capability benchmarks (coding/reasoning) scored below 55%.")
        return VerdictType.SUSPECTED_SPOOF, rationale

    if high_flags or medium_flags:
        for f in high_flags + medium_flags:
            rationale.append(f"[{f.severity.value.upper()}] {f.code.value}: {f.message}")
        return VerdictType.PROXY_MODIFIED, rationale

    rationale.append("No spoofing, truncation, tool corruption, or hidden system prompt flags detected.")
    return VerdictType.GENUINE, rationale


def render_markdown_report(report: AuditReport, probe_logs: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        f"# LLM Reality Audit Report — `{report.requested_model}`",
        "",
        f"- **Timestamp (UTC):** {report.timestamp}",
        f"- **Target URL:** `{redact_url(report.target_url)}`",
        f"- **Protocol:** `{report.protocol.value}`",
        f"- **Profile:** `{report.profile.value}`",
        f"- **Mode:** `{'budget-safe' if report.budget_safe else 'full'}`",
        f"- **Observed Response Models:** {', '.join(f'`{m}`' for m in report.observed_models) or 'None reported'}",
        f"- **Verdict:** **{report.verdict.value}**",
        "",
        "## Verdict Rationale",
        "",
    ]
    for item in report.verdict_rationale:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## Telemetry Summary",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Total Requests | {report.total_requests} (failed: {report.failed_requests}) |",
            f"| Input Tokens | {report.total_input_tokens} |",
            f"| Cached Tokens | {report.total_cached_tokens} |",
            f"| Output Tokens | {report.total_output_tokens} |",
            f"| Reasoning Tokens | {report.total_reasoning_tokens} |",
            f"| Median TTFT | {report.median_ttft_ms:.1f} ms |",
            f"| Median Speed | {report.median_tps:.1f} tok/s |",
            "",
            "## Suite Scorecard",
            "",
            "| Suite | Status | Score | Summary |",
            "| :--- | :--- | ---: | :--- |",
        ]
    )
    for s in report.suites:
        lines.append(f"| `{s.suite_name}` | `{s.status}` | {s.score:.1f} | {s.summary} |")

    lines.extend(["", "## Red Flags", ""])
    if not report.red_flags:
        lines.append("No red flags raised.")
    else:
        for f in report.red_flags:
            lines.append(f"### `{f.code.value}` ({f.severity.value.upper()}) — `{f.suite}.{f.test_name}`")
            lines.append(f"{f.message}")
            if f.evidence:
                lines.append("")
                lines.append("```json")
                lines.append(json.dumps(f.evidence, ensure_ascii=False, indent=2)[:1500])
                lines.append("```")
            lines.append("")

    if probe_logs:
        lines.extend(["## Auto-Detection Probes", ""])
        for p in probe_logs:
            lines.append(
                f"- `{p['protocol']}`: HTTP {p['http_status']}, matched={p['matched']}, error={p.get('error') or 'none'}"
            )

    lines.extend(["", "## Detailed Test Results", ""])
    for s in report.suites:
        lines.append(f"### Suite: `{s.suite_name}` ({s.status}, {s.score:.1f}/100)")
        lines.append("")
        for t in s.tests:
            lines.append(f"- **`{t.name}`** [`{t.status}`, score={t.score:.2f}]: {t.summary}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_rich_summary(report: AuditReport, console: Console) -> None:
    verdict_style = {
        VerdictType.GENUINE: "bold green",
        VerdictType.PROXY_MODIFIED: "bold yellow",
        VerdictType.SUSPECTED_SPOOF: "bold red",
        VerdictType.INCONCLUSIVE: "bold magenta",
    }[report.verdict]

    table = Table(title=f"LLM Reality Audit — {report.requested_model} ({report.protocol.value})")
    table.add_column("Suite", style="cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Score", justify="right")
    table.add_column("Details")

    status_colors = {
        "pass": "green",
        "warn": "yellow",
        "fail": "red",
        "skip": "dim",
        "error": "magenta",
    }

    for s in report.suites:
        col = status_colors.get(s.status, "white")
        table.add_row(
            s.suite_name,
            f"[{col}]{s.status.upper()}[/{col}]",
            f"{s.score:.1f}",
            s.summary,
        )

    console.print(table)

    if report.red_flags:
        rf_lines = [
            f"[bold]{f.code.value}[/bold] ([{ 'red' if f.severity in (Severity.CRITICAL, Severity.HIGH) else 'yellow'}]{f.severity.value}[/]): {f.message}"
            for f in report.red_flags
        ]
        console.print(Panel("\n".join(rf_lines), title="Red Flags Detected", border_style="red"))
    else:
        console.print(Panel("No red flags detected.", title="Red Flags Detected", border_style="green"))

    tel = (
        f"Requests: {report.total_requests} (failed {report.failed_requests}) | "
        f"Tokens in/cached/out/reas: {report.total_input_tokens}/{report.total_cached_tokens}/"
        f"{report.total_output_tokens}/{report.total_reasoning_tokens} | "
        f"Median TTFT: {report.median_ttft_ms:.1f}ms | Median Speed: {report.median_tps:.1f} tok/s\n"
        f"Observed Models: {', '.join(report.observed_models) or 'none'} | Artifacts: {report.output_dir}"
    )
    console.print(Panel(tel, title="Telemetry & Artifacts", border_style="blue"))
    console.print(
        Panel(
            f"[{verdict_style}]{report.verdict.value}[/{verdict_style}]\n"
            + "\n".join(f"• {r}" for r in report.verdict_rationale),
            title="Final Verdict",
            border_style="white",
        )
    )


async def run_audit(config: AuditConfig, console: Console | None = None) -> AuditReport:
    console = console or Console()
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = config.output_dir / f"{sanitize_model_dirname(config.model)}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl_path = run_dir / "raw.jsonl"

    def write_raw_log(entry: dict[str, Any]) -> None:
        with raw_jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    adapter, probe_logs = await create_adapter(config, raw_logger=write_raw_log)
    ctx = SuiteContext(config=config, adapter=adapter)
    suites_to_run = config.resolved_suites()
    suite_results: list[SuiteResult] = []

    try:
        for suite_name in suites_to_run:
            suite_cls = SUITE_REGISTRY[suite_name]
            suite = suite_cls()
            console.log(f"[cyan]Running suite:[/cyan] {suite_name} ...")
            res = await suite.run(ctx)
            suite_results.append(res)
    finally:
        await adapter.aclose()

    all_flags: list[RedFlag] = []
    for s in suite_results:
        all_flags.extend(s.red_flags)

    observed_models = list(
        dict.fromkeys(r.response_model for r in ctx.responses if r.response_model)
    )
    ttfts = [r.ttft_ms for r in ctx.responses if not r.error and r.ttft_ms > 0]
    tpss = [r.tokens_per_sec for r in ctx.responses if not r.error and r.tokens_per_sec > 0]
    failed_requests = sum(1 for r in ctx.responses if r.error or r.http_status >= 400 or r.http_status == 0)

    verdict, rationale = compute_verdict(
        suite_results,
        all_flags,
        total_requests=len(ctx.responses),
        failed_requests=failed_requests,
    )

    report = AuditReport(
        timestamp=datetime.now(timezone.utc).isoformat(),
        target_url=config.base_url,
        requested_model=config.model,
        observed_models=observed_models,
        protocol=adapter.protocol,
        profile=config.profile,
        budget_safe=(not config.full and config.max_context is None),
        suites=suite_results,
        red_flags=all_flags,
        verdict=verdict,
        verdict_rationale=rationale,
        total_input_tokens=sum(r.usage.input_tokens for r in ctx.responses),
        total_output_tokens=sum(r.usage.output_tokens for r in ctx.responses),
        total_reasoning_tokens=sum(r.usage.reasoning_tokens for r in ctx.responses),
        total_cached_tokens=sum(r.usage.cached_tokens for r in ctx.responses),
        median_ttft_ms=round(statistics.median(ttfts), 1) if ttfts else 0.0,
        median_tps=round(statistics.median(tpss), 1) if tpss else 0.0,
        total_requests=len(ctx.responses),
        failed_requests=failed_requests,
        output_dir=str(run_dir),
    )

    report_md = render_markdown_report(report, probe_logs)
    (run_dir / "report.md").write_text(report_md, encoding="utf-8")
    (run_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    render_rich_summary(report, console)
    return report
