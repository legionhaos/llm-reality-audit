from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

_SKILL_ROOT = Path(__file__).resolve().parent.parent
if str(_SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(_SKILL_ROOT))

from scripts.config import AuditConfig, load_env_file, parse_header_strings
from scripts.models import ProfileType, ProtocolType, VerdictType
from scripts.runner import run_audit

app = typer.Typer(
    name="llm-audit",
    help="Audit LLM APIs & proxy relays for model spoofing, context truncation, fake reasoning, and broken tool calls.",
    add_completion=False,
)


def _env_first(*keys: str) -> Optional[str]:
    for k in keys:
        val = os.environ.get(k)
        if val:
            return val
    return None


@app.command()
def audit(
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Target API base URL or endpoint URL."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="API key / bearer token."),
    model: Optional[str] = typer.Option(None, "--model", help="Requested model identifier."),
    protocol: Optional[ProtocolType] = typer.Option(
        None,
        "--protocol",
        case_sensitive=False,
        help="API protocol: auto, openai_chat, openai_responses, anthropic, gemini.",
    ),
    profile: Optional[ProfileType] = typer.Option(
        None,
        "--profile",
        case_sensitive=False,
        help="Header preset profile: raw, codex, claude-code.",
    ),
    header: list[str] = typer.Option(
        [],
        "--header",
        "-H",
        help="Custom HTTP header in 'Key: Value' format (repeatable).",
    ),
    budget_safe: Optional[bool] = typer.Option(
        None,
        "--budget-safe/--no-budget-safe",
        help="Run cheap forensic/fingerprint/tools suites only by default.",
    ),
    full: bool = typer.Option(
        False,
        "--full",
        help="Run all 6 suites including coding, reasoning, and long-context needles.",
    ),
    max_context: Optional[int] = typer.Option(
        None,
        "--max-context",
        help="Enable long-context needle test up to this token count (e.g. 128000).",
    ),
    suite: list[str] = typer.Option(
        [],
        "--suite",
        "-s",
        help="Explicit suite(s) to run: forensics, fingerprint, tools, coding, reasoning, context.",
    ),
    env_file: Optional[Path] = typer.Option(None, "--env-file", help="Path to .env configuration file."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", help="Directory to store raw.jsonl and report.md."),
    timeout: Optional[float] = typer.Option(None, "--timeout", help="HTTP request timeout in seconds."),
    concurrency: int = typer.Option(4, "--concurrency", min=1, max=16, help="Max concurrent probes for load tests."),
    hybrid_tokens: int = typer.Option(22000, "--hybrid-tokens", help="Token size for hybrid routing check."),
    no_stream: bool = typer.Option(False, "--no-stream", help="Disable SSE streaming (TTFT falls back to total latency)."),
    expect_reasoning: Optional[bool] = typer.Option(
        None,
        "--expect-reasoning/--no-expect-reasoning",
        help="Force expecting (or not expecting) reasoning tokens/effort sensitivity.",
    ),
    strict_exit: bool = typer.Option(
        False,
        "--strict-exit",
        help="Exit with code 2 when verdict indicates spoofing or degradation.",
    ),
) -> None:
    if sys.platform == "win32":
        for stream_obj in (sys.stdout, sys.stderr):
            reconf = getattr(stream_obj, "reconfigure", None)
            if callable(reconf):
                try:
                    reconf(encoding="utf-8", errors="replace")
                except Exception:
                    pass
    console = Console()
    load_env_file(env_file)

    resolved_base_url = base_url or _env_first("LLM_AUDIT_BASE_URL", "OPENAI_BASE_URL", "ANTHROPIC_BASE_URL")
    resolved_api_key = api_key or _env_first("LLM_AUDIT_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY") or ""
    resolved_model = model or _env_first("LLM_AUDIT_MODEL")

    if not resolved_base_url:
        console.print("[red]Error:[/red] --base-url (or LLM_AUDIT_BASE_URL) is required.")
        raise typer.Exit(code=1)
    if not resolved_model:
        console.print("[red]Error:[/red] --model (or LLM_AUDIT_MODEL) is required.")
        raise typer.Exit(code=1)

    proto_env = _env_first("LLM_AUDIT_PROTOCOL")
    resolved_protocol = protocol or (ProtocolType(proto_env.lower()) if proto_env else ProtocolType.AUTO)

    prof_env = _env_first("LLM_AUDIT_PROFILE")
    resolved_profile = profile or (ProfileType(prof_env.lower()) if prof_env else ProfileType.RAW)

    try:
        parsed_headers = parse_header_strings(header, _env_first("LLM_AUDIT_HEADERS"))
    except ValueError as exc:
        console.print(f"[red]Header error:[/red] {exc}")
        raise typer.Exit(code=1)

    if budget_safe is None:
        env_bs = _env_first("LLM_AUDIT_BUDGET_SAFE")
        resolved_budget_safe = False if full else (env_bs.lower() != "false" if env_bs else True)
    else:
        resolved_budget_safe = False if full else budget_safe

    resolved_max_ctx = max_context
    if resolved_max_ctx is None and not resolved_budget_safe:
        env_ctx = _env_first("LLM_AUDIT_MAX_CONTEXT")
        if env_ctx and env_ctx.isdigit():
            resolved_max_ctx = int(env_ctx)

    resolved_out_dir = output_dir or Path(_env_first("LLM_AUDIT_OUTPUT_DIR") or "results")
    resolved_timeout = timeout or float(_env_first("LLM_AUDIT_TIMEOUT") or 90.0)

    cfg = AuditConfig(
        base_url=resolved_base_url,
        api_key=resolved_api_key,
        model=resolved_model,
        protocol=resolved_protocol,
        profile=resolved_profile,
        headers=parsed_headers,
        budget_safe=resolved_budget_safe,
        full=full or (not resolved_budget_safe and not suite),
        max_context=resolved_max_ctx,
        suites=suite,
        timeout=resolved_timeout,
        concurrency=concurrency,
        stream=not no_stream,
        output_dir=resolved_out_dir,
        hybrid_context_tokens=hybrid_tokens,
        expect_reasoning=expect_reasoning,
    )

    try:
        report = asyncio.run(run_audit(cfg, console=console))
    except Exception as exc:
        console.print(f"[red]Audit failed:[/red] {exc}")
        raise typer.Exit(code=1)

    if strict_exit and report.verdict == VerdictType.SUSPECTED_SPOOF:
        raise typer.Exit(code=2)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
