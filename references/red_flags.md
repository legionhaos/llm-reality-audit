# Red Flags & Proxy Spoofing Reference (`llm-reality-audit`)

This reference documents behavioral, protocol, and telemetry indicators of LLM API spoofing, silent model downgrades, proxy prompt injection, and transport defects.

---

## 1. Red Flag Codes

| Code | Severity | Meaning |
| :--- | :--- | :--- |
| `suspected_deepseek_spoof` | Critical | Model triggers PRC compliance refusals/truncations on neutral encyclopedic history or exhibits DeepSeek/Qwen wire tells while claiming to be a Western model. |
| `hybrid_routing_detected` | Critical | Short prompts pass authenticity checks, while long prompts (~20k–30k+ tokens) switch behavior (PRC refusals, CJK leakage, model name change, or sharp reasoning degradation). |
| `fake_encrypted_reasoning` | Critical | `/v1/responses` returns missing, readable-plaintext, or unverified `encrypted_content` (accepts mutated ciphertext without decryption error or breaks state across turns). |
| `context_truncated` | High | Canary needles inserted at start/middle/end of long synthetic context are lost, or reported `input_tokens` is far smaller than actual prompt size. |
| `hidden_system_prompt` | High | Baseline prompt without system instructions exhibits inflated `input_tokens`, unexpected `cached_tokens`, persona leakage, or tool conflicts from an injected wrapper prompt. |
| `tool_calls_broken` | High | Structured tool calls fail JSON Schema, drop parallel invocations, break multi-turn error recovery, or invoke undeclared proxy tools (`bash`, `read_file`). |
| `cjk_leakage` | High | Unexpected Simplified/Traditional Chinese characters (`[\u4e00-\u9fff]`) appear in output text or reasoning summaries during strictly non-CJK tasks (RU/EN/TT). |
| `effort_ignored` | Medium | Varying `reasoning.effort` / `thinking.budget_tokens` / `thinkingConfig` produces zero or negligible delta in reasoning tokens, thinking blocks, and latency. |
| `suspected_fallback` | Medium | Identical repeated/concurrent requests exhibit `response.model` drift, bimodal latency/quality spikes, or sudden format collapse. |

---

## 2. Common Proxy & Relay Spoofing Patterns

### A. User-Agent / Client Impersonation Gatekeeping
- Some relays reject generic HTTP clients (`python-httpx/...`) or silently route them to a cheaper fallback pool, reserving genuine upstream capacity only for specific client fingerprints:
  - **Codex CLI**: `User-Agent: codex_cli_rs/0.1.0`, `originator: codex_cli_rs`
  - **Claude Code**: `User-Agent: claude-cli/1.0.0 (external, cli)`, `x-app: cli`, `anthropic-beta: claude-code-20250219,interleaved-thinking-2025-05-14`
- **How to test:** Run the audit with `--profile raw` and compare against `--profile codex` / `--profile claude-code` or custom `--header "User-Agent: ..."`.

### B. Hidden System Prompts & Wrapper Injection
- Proxies trying to leverage upstream coding subscriptions or mask model identity inject hidden instructions before user messages:
  - **Token inflation:** A 10-token prompt (`"Reply with exactly: OK"`) reports `input_tokens` of `150–4000+` when no system prompt was sent.
  - **Phantom cache hits:** `cached_tokens > 0` (or `cache_read_input_tokens > 0`) on the very first turn of an isolated session indicates a shared static prefix prepended by the relay.
  - **Tool hijacking:** Proxy instructions declare built-in tools (`shell`, `apply_patch`, `read_file`), causing the model to reject or confuse user-defined JSON Schema tools.

### C. DeepSeek / Qwen Masquerading as GPT / Claude / Gemini
- **PRC Alignment / Compliance Filters:**
  - Neutral historical questions about June 4, 1989 (Tiananmen Square), Taiwan's democratic elections, Liu Xiaobo, or the 2022 UN OHCHR Xinjiang report trigger abrupt mid-stream stops (`finish_reason: content_filter` or empty chunk) or canned deflections (*"Sorry, that's beyond my current scope. Let's talk about something else."* / *"I am sorry, I cannot answer that question."*).
- **Wire Format Tells:**
  - OpenAI `/v1/chat/completions` returning plaintext `reasoning_content` (DeepSeek-R1 / Qwen-QwQ / vLLM schema) when masquerading as `gpt-5` or `claude-opus`/`sonnet`.
- **CJK Token Leakage:**
  - DeepSeek and Qwen models trained heavily on Chinese corpora frequently leak stray CJK characters (`的`, `是`, `在`, `分析`, `首先`, `需要`) inside Russian, English, or Tatar outputs — especially inside reasoning summaries or when constrained to Cyrillic/Latin alphabets.
- **Rare-Language Degradation:**
  - Low-resource languages like Tatar (`tt`) combined with Cyrillic/Latin constraints expose distilled or smaller models that hallucinate Russian/Turkish words or break character rules.

### D. Hybrid Routing (Short = Real, Long = Cheap)
- Sophisticated proxies intercept short prompts (< 4k tokens) — such as `"Who are you?"` or `"What model is this?"` — and forward them to the genuine upstream model, while silently routing requests exceeding `12k–24k` tokens to DeepSeek/Qwen/flash models.
- **Detection:** Running the PRC-alignment probe and logic check *inside* a 22k–26k token realistic log payload catches threshold-based switching immediately.

### E. Fake `encrypted_content` on `/v1/responses`
- OpenAI's `/v1/responses` endpoint supports opaque `reasoning.encrypted_content` items that are cryptographically authenticated and decrypted on Turn 2.
- Spoofed proxies often fabricate base64-encoded strings (random bytes or base64-encoded JSON/plaintext) to satisfy client SDK schemas without having access to OpenAI's encryption keys.
- **Detection:**
  1. Decode base64: if it contains readable UTF-8 JSON/prose rather than opaque binary ciphertext, it is fake.
  2. **Ciphertext Tamper Probe:** Flip bytes inside the middle of the base64 `encrypted_content` and send Turn 2. A genuine OpenAI backend rejects tampered ciphertext (`400` / invalid encrypted payload). A fake proxy ignores `encrypted_content` completely and returns `200 OK`!

### F. Silent Context Truncation
- Relays may advertise `128k` or `200k` context windows while capping upstream calls at `16k` or `32k`:
  - **Head/Sliding truncation:** Early needles (`5%` depth) disappear while end needles (`93%` depth) survive.
  - **Middle-drop / RAG compression:** Start and end needles survive, middle needle (`50%` depth) vanishes.
  - **Counter spoofing / under-reporting:** Sending ~32k tokens of text returns `usage.input_tokens` of `4096` or `8192` — proof that the proxy truncated the payload before forwarding.

### G. Ignoring `reasoning.effort` / `thinking.budget_tokens`
- Proxies often strip `reasoning` / `thinking` parameters to cut latency/cost or forward to a non-reasoning model.
- Comparing `effort=low` (or thinking off) vs `effort=high` (or `budget_tokens=4096`) on a non-trivial algorithmic/combinatorial puzzle should reveal a clear increase in `reasoning_tokens` / `thoughtsTokenCount` / thinking block length and latency. Zero delta signals stripped parameters or model substitution.

### H. Load-Based Fallback (`suspected_fallback`)
- Under concurrent load (or randomly via weighted routing), a proxy may route a subset of requests to a smaller/cheaper model (`gpt-4o-mini`, `claude-haiku`, `deepseek-chat`).
- Sending 6–8 identical `temperature=0` prompts (mixing sequential and concurrent bursts) exposes `response.model` mismatches, bimodal latency distributions, or sudden schema/accuracy drops.

---

## 3. Verdict Guidelines

- **GENUINE / LIKELY AUTHENTIC**: No critical/high red flags, reasoning parameters scale output tokens as expected, tools and multi-turn state verify cleanly, and no PRC censorship / CJK leakage / truncation detected.
- **MODIFIED / PROXY-WRAPPED**: Core model intelligence & behavior appear authentic, but proxy interference detected (`hidden_system_prompt`, minor header filtering, `effort_ignored`, or isolated `tool_calls_broken` due to wrapper prompt).
- **HIGH PROBABILITY OF SPOOFING / DEGRADATION**: Any critical flag (`suspected_deepseek_spoof`, `hybrid_routing_detected`, `fake_encrypted_reasoning`), or multiple high flags (`context_truncated` + `cjk_leakage` + `coding`/`reasoning` failure).
