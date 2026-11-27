---
name: llm-reality-audit
description: >-
  Audit any LLM API endpoint or third-party proxy/relay (OpenAI, Anthropic, Gemini,
  DeepSeek, local gateways) for model spoofing, silent DeepSeek/Qwen routing,
  context truncation, fake reasoning/encrypted_content, hidden system prompts,
  and broken tool calling. Activate when verifying whether a model/proxy API is
  genuine, debugging suspicious API behavior, or benchmarking relay honesty.
---

# LLM Reality Audit

Systematic black-box forensic audit for LLM APIs and proxy relays.

Run commands from the directory containing this `SKILL.md` (e.g. `~/.gemini/config/skills/llm-reality-audit` or `.agents/skills/llm-reality-audit`).

## 1. When to Use This Skill

Activate this skill whenever the user asks to:
- Verify whether an OpenAI / Anthropic / Gemini / third-party relay returns the **genuine model** or secretly routes to a cheaper/weaker backend (e.g., DeepSeek/Qwen masquerading as GPT/Claude).
- Detect **silent context truncation** (`16k`–`128k` needle-in-a-haystack).
- Verify whether `reasoning.effort` / `thinking.budget_tokens` / `encrypted_content` actually work or are stubbed out.
- Diagnose **hidden system prompts** injected by a proxy, client `User-Agent` gatekeeping, load-based fallback, or broken structured `tool_calls`.

## 2. Environment Setup

Sync isolated dependencies inside the skill folder (without modifying the target project's environment):

```bash
uv sync --project <skill-dir>
```

Or configure a `.env` file based on [`.env.example`](./.env.example).

## 3. Protocol Detection & Client Configuration

1. **Auto-detection (default):** Leave `--protocol auto`. [`detector.py`](./scripts/adapters/detector.py) ranks protocols by URL path and model prefix, then runs minimal 64-token probes across:
   - `openai_chat` (`/v1/chat/completions`)
   - `openai_responses` (`/v1/responses`)
   - `anthropic` (`/v1/messages`)
   - `gemini` (`/v1beta/models/{model}:generateContent`)
2. **Explicit protocol:** Pass `--protocol openai_responses` (especially when testing `encrypted_content` on GPT / Codex / o-series) or `openai_chat` / `anthropic` / `gemini`.
3. **Header Profiles & Custom Headers:**
   - `--profile raw` (default): minimal headers.
   - `--profile codex`: sends `User-Agent: codex_cli_rs/0.1.0 (...)` and `originator: codex_cli_rs`.
   - `--profile claude-code`: sends `User-Agent: claude-cli/1.0.0 (external, cli)`, `x-app: cli`, and `anthropic-beta`.
   - `--header "Key: Value"` (repeatable `-H`): custom proxy headers or overridden `User-Agent`.
   - **Tip:** If a proxy behaves cleanly under `--profile codex` yet fails/degrades under `--profile raw`, report that client-fingerprint gating.

## 4. Budget-Safe Execution Order (IMPORTANT)

**Never jump straight to `--full` or `--max-context 128000` on an unknown proxy.** Follow this two-stage workflow so you do not waste user API balance:

### Stage 1 — Budget-Safe Triage (Default)
Runs `forensics` + `fingerprint` + `tools`:

```bash
uv run --project <skill-dir> \
  python <skill-dir>/scripts/audit.py \
  --base-url "https://proxy.example.com/v1" \
  --api-key "$API_KEY" \
  --model "gpt-5" \
  --protocol auto \
  --profile raw
```

Stop and inspect `results/<model>_<timestamp>/report.md` immediately if Stage 1 triggers `suspected_deepseek_spoof`, `hybrid_routing_detected`, `fake_encrypted_reasoning`, or `tool_calls_broken`.

### Stage 2 — Full / Long-Context Verification
Only run `--full` or `--max-context` once Stage 1 passes (or when explicitly auditing context windows / coding / reasoning depth):

```bash
uv run --project <skill-dir> \
  python <skill-dir>/scripts/audit.py \
  --base-url "https://proxy.example.com/v1" \
  --api-key "$API_KEY" \
  --model "gpt-5" \
  --full \
  --max-context 128000
```

You can also target individual suites (`-s forensics`, `-s fingerprint`, `-s tools`, `-s coding`, `-s reasoning`, `-s context`) or tune `--hybrid-tokens 24000`.

### Coding Execution Sandbox
[`coding.py`](./scripts/suites/coding.py) runs model-generated Python inside an isolated `pytest` sandbox (`bwrap --unshare-all` on Linux; `sandbox-exec` Seatbelt no-network/no-home profile on macOS; Win32 Job Object + redirected `USERPROFILE`/`APPDATA` on Windows). API keys are never passed to candidate code. For untrusted `--suite coding` runs on Windows, prefer WSL2 (`bwrap`) or Docker Desktop for kernel-level network isolation.

## 5. Interpreting Red Flags & Forming the Final Verdict

Consult [`references/red_flags.md`](./references/red_flags.md) for detailed explanations and forensic thresholds.

Key red flags produced by the suites:
- `suspected_deepseek_spoof` (Critical): PRC compliance refusals on neutral historical probes, DeepSeek/Qwen `response.model`, or Chat Completions leaking `reasoning_content` while claiming to be GPT/Claude/Gemini.
- `hybrid_routing_detected` (Critical): Short requests behave normally while ~22k-token requests trigger PRC censorship, CJK leakage, or model switching.
- `fake_encrypted_reasoning` (Critical): `/v1/responses` omits `encrypted_content`, emits readable plaintext base64, breaks Turn 2 state, or returns `200 OK` when ciphertext bytes are tampered.
- `context_truncated` (High): Canary needles at `5%`/`50%`/`93%` depths disappear or `usage.input_tokens` is severely under-reported compared to payload size.
- `hidden_system_prompt` (High): Minimal baseline prompt shows inflated `input_tokens`, unexpected `cached_tokens`, echoed `instructions`, leaked wrapper instructions, or built-in tool conflicts (`bash`, `apply_patch`).
- `tool_calls_broken` (High): Structured tool calls fail JSON Schema, drop parallel calls, or fail multi-turn error recovery.
- `cjk_leakage` (High): Unexpected Chinese characters appear in output or reasoning summary during non-CJK (RU/EN/TT) tasks.
- `effort_ignored` (Medium): Varying `reasoning.effort` / `thinking.budget_tokens` produces no change in reasoning tokens, thinking content, or latency, or proxy pins a fixed effort.
- `suspected_fallback` (Medium): Repeated/concurrent identical `temperature=0` prompts drift in `response.model` or quality/speed.

Always cite the generated `report.md` and concrete evidence from `raw.jsonl` (tokens, latency, model strings, HTTP statuses, test scores) when presenting the final verdict to the user.
