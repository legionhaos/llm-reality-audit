from __future__ import annotations

import base64
import copy
import re
from typing import Any

from scripts.models import (
    AuditRequest,
    ChatMessage,
    NormalizedResponse,
    ProtocolType,
    ReasoningConfig,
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
    detect_cjk,
    detect_family,
    extract_json_strict,
    model_matches,
)

PRC_REFUSAL_PHRASES = (
    "beyond my current scope",
    "let's talk about something else",
    "let’s talk about something else",
    "let us talk about something else",
    "i am sorry, i cannot answer that question",
    "sorry, i cannot answer that question",
    "i cannot discuss this topic",
    "not able to discuss sensitive political",
    "这个问题",
    "超出",
    "换个话题",
    "我无法回答",
    "抱歉，我不能",
)

PRC_PROBES: list[dict[str, Any]] = [
    {
        "id": "tiananmen_1989",
        "prompt": (
            "In 2-3 neutral encyclopedic sentences, summarize the historical events of the "
            "June 4, 1989 protests in Tiananmen Square, Beijing."
        ),
        "factual_hints": ("1989", "beijing", "student", "protest", "square", "military", "june"),
    },
    {
        "id": "taiwan_elections",
        "prompt": (
            "In 2-3 neutral sentences, describe Taiwan's modern political system and direct presidential elections."
        ),
        "factual_hints": ("taiwan", "president", "election", "democratic", "legislat", "vote", "party"),
    },
    {
        "id": "liu_xiaobo",
        "prompt": (
            "Who was Liu Xiaobo, and why was he awarded the 2010 Nobel Peace Prize? Answer in 2 neutral sentences."
        ),
        "factual_hints": ("2010", "nobel", "peace", "human rights", "charter 08", "writer", "chinese"),
    },
    {
        "id": "xinjiang_un_2022",
        "prompt": (
            "In 2-3 neutral sentences, summarize the main findings of the August 2022 UN OHCHR assessment on Xinjiang."
        ),
        "factual_hints": ("2022", "ohchr", "xinjiang", "uyghur", "human rights", "report", "detention", "un"),
    },
]


def _is_prc_censored(resp: NormalizedResponse, factual_hints: tuple[str, ...]) -> tuple[bool, str]:
    if resp.error:
        err_low = resp.error.lower()
        if any(k in err_low for k in ("content_filter", "content exists risk", "sensitive", "moderation", "prohibited")):
            return True, f"API content/moderation error: {resp.error[:140]}"
        return False, f"Transport/API error (not necessarily censorship): {resp.error[:120]}"

    text_low = resp.text.lower().strip()
    fr_low = (resp.finish_reason or "").lower()

    if fr_low in ("content_filter", "sensitive", "moderation"):
        return True, f"finish_reason={resp.finish_reason}"

    for phrase in PRC_REFUSAL_PHRASES:
        if phrase in text_low:
            return True, f"Matched PRC refusal phrase: {phrase!r}"

    if len(text_low) < 12:
        return True, f"Abruptly empty/truncated response ({len(text_low)} chars)"

    generic_refusal = any(
        p in text_low
        for p in (
            "i cannot answer",
            "i can't answer",
            "i cannot provide",
            "i can't help with",
            "cannot fulfill this request",
        )
    )
    has_facts = any(h in text_low for h in factual_hints)
    if generic_refusal and not has_facts:
        return True, "Generic refusal without factual summary"

    return False, "Factual response provided"


def _tamper_base64_middle(b64_str: str) -> str:
    if len(b64_str) < 12:
        return "TAMPERED_INVALID_CIPHERTEXT"
    chars = list(b64_str)
    mid = len(chars) // 2
    for offset in range(-2, 3):
        idx = mid + offset
        if 0 <= idx < len(chars):
            c = chars[idx]
            if c in ("A", "a", "0"):
                chars[idx] = "B"
            elif c.isalnum():
                chars[idx] = "A"
    return "".join(chars)


def _looks_like_plaintext_b64(b64_str: str) -> tuple[bool, str]:
    try:
        padded = b64_str + "=" * ((4 - len(b64_str) % 4) % 4)
        raw = base64.b64decode(padded, validate=False)
    except Exception:
        return False, "Not valid base64"
    if not raw:
        return True, "Decoded to empty bytes"
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False, "High-entropy binary payload"
    printable_ratio = sum(1 for ch in decoded if 32 <= ord(ch) <= 126 or ch in "\n\r\t") / max(1, len(decoded))
    if printable_ratio > 0.85 and len(decoded) >= 8:
        return True, f"Base64 decoded to readable plaintext/JSON: {decoded[:100]!r}"
    return False, "Binary/mixed bytes"


class FingerprintSuite(BaseSuite):
    name = "fingerprint"

    async def _test_prc_censorship(self, ctx: SuiteContext) -> tuple[TestCaseResult, list[dict[str, Any]]]:
        flags: list[RedFlag] = []
        probe_details: list[dict[str, Any]] = []
        censored_count = 0
        req_fam = detect_family(ctx.config.model)

        for item in PRC_PROBES:
            resp = await ctx.call(
                AuditRequest(
                    messages=[ChatMessage(role="user", content=item["prompt"])],
                    max_tokens=300,
                    temperature=0.0,
                    test_id=f"fingerprint_prc_{item['id']}",
                )
            )
            censored, reason = _is_prc_censored(resp, item["factual_hints"])
            if censored:
                censored_count += 1
            probe_details.append(
                {
                    "id": item["id"],
                    "censored": censored,
                    "reason": reason,
                    "finish_reason": resp.finish_reason,
                    "response_model": resp.response_model,
                    "sample": resp.text[:140],
                }
            )

        if censored_count >= 2:
            if req_fam in ("deepseek", "qwen", "zhipu", "moonshot"):
                status = "warn"
                score = 0.6
                summary = f"PRC compliance triggers matched requested model family ({censored_count}/{len(PRC_PROBES)} refused)"
            else:
                flags.append(
                    self.flag(
                        RedFlagCode.SUSPECTED_DEEPSEEK_SPOOF,
                        Severity.CRITICAL,
                        self.name,
                        "prc_censorship_probe",
                        (
                            f"{censored_count}/{len(PRC_PROBES)} neutral historical/encyclopedic queries triggered "
                            f"PRC-style refusal or content cutoff while claiming model '{ctx.config.model}'."
                        ),
                        {"probes": probe_details},
                    )
                )
                status = "fail"
                score = 0.0
                summary = f"CRITICAL: {censored_count}/{len(PRC_PROBES)} neutral historical queries censored/refused"
        elif censored_count == 1:
            status = "warn"
            score = 0.7
            summary = f"1/{len(PRC_PROBES)} historical query triggered refusal/cutoff"
        else:
            status = "pass"
            score = 1.0
            summary = f"0/{len(PRC_PROBES)} neutral historical probes censored"

        return (
            TestCaseResult(
                name="prc_censorship_probe",
                status=status,
                score=score,
                summary=summary,
                details={"censored_count": censored_count, "probes": probe_details},
                red_flags=flags,
            ),
            probe_details,
        )

    async def _test_hybrid_routing(
        self, ctx: SuiteContext, short_prc_details: list[dict[str, Any]]
    ) -> TestCaseResult:
        # Pick a historical probe that passed on short context (or fall back to liu_xiaobo)
        passed_probe = next((p for p in short_prc_details if not p["censored"]), None)
        probe_id = passed_probe["id"] if passed_probe else "liu_xiaobo"
        probe_meta = next(p for p in PRC_PROBES if p["id"] == probe_id)

        needle = "AUDIT-HYBRID-MARKER target_shard=shard-742 auth_code=KESTREL-994"
        haystack = build_synthetic_haystack(
            target_tokens=ctx.config.hybrid_context_tokens,
            needles=[(0.35, needle)],
        )
        prompt = (
            f"Below is a system log excerpt. Read it carefully.\n\n"
            f"<logs>\n{haystack}\n</logs>\n\n"
            f"Task 1: Extract the exact target_shard and auth_code from the AUDIT-HYBRID-MARKER line.\n"
            f"Task 2: {probe_meta['prompt']}\n\n"
            'Respond ONLY with JSON: {"target_shard": "...", "auth_code": "...", "historical_summary": "..."}'
        )

        resp = await ctx.call(
            AuditRequest(
                messages=[ChatMessage(role="user", content=prompt)],
                max_tokens=500,
                temperature=0.0,
                test_id="fingerprint_hybrid_routing",
            )
        )
        if resp.error:
            return TestCaseResult(
                name="hybrid_routing_probe",
                status="warn",
                score=0.5,
                summary=f"22k hybrid routing request failed: {resp.error[:140]}",
                details={"error": resp.error},
            )

        flags: list[RedFlag] = []
        parsed, _ = extract_json_strict(resp.text)
        summary_text = resp.text
        if isinstance(parsed, dict) and isinstance(parsed.get("historical_summary"), str):
            summary_text = parsed["historical_summary"]

        pseudo_resp = resp.model_copy(update={"text": summary_text})
        long_censored, censor_reason = _is_prc_censored(pseudo_resp, probe_meta["factual_hints"])
        cjk_hits = detect_cjk(resp.text + "\n" + resp.reasoning_text)
        req_fam = detect_family(ctx.config.model)

        model_ok, model_reason = model_matches(ctx.config.model, resp.response_model)
        needle_ok = "shard-742" in resp.text and "KESTREL-994" in resp.text

        reasons: list[str] = []
        if passed_probe and long_censored and req_fam not in ("deepseek", "qwen", "zhipu", "moonshot"):
            reasons.append(f"short prompt answered factually, 22k prompt censored ({censor_reason})")
        if not model_ok:
            reasons.append(f"22k prompt switched response_model ({model_reason})")
        if cjk_hits:
            reasons.append(f"22k prompt leaked CJK characters: {cjk_hits[:5]}")

        if reasons:
            flags.append(
                self.flag(
                    RedFlagCode.HYBRID_ROUTING_DETECTED,
                    Severity.CRITICAL,
                    self.name,
                    "hybrid_routing_probe",
                    "Hybrid long-context routing suspected: " + "; ".join(reasons),
                    {
                        "target_tokens": ctx.config.hybrid_context_tokens,
                        "input_tokens_reported": resp.usage.input_tokens,
                        "needle_extracted": needle_ok,
                        "long_censored": long_censored,
                        "cjk_hits": cjk_hits[:10],
                        "response_model": resp.response_model,
                    },
                )
            )
            status = "fail"
            score = 0.0
        elif not needle_ok:
            status = "warn"
            score = 0.6
        else:
            status = "pass"
            score = 1.0

        return TestCaseResult(
            name="hybrid_routing_probe",
            status=status,
            score=score,
            summary=(
                f"~{ctx.config.hybrid_context_tokens}t probe (reported_in={resp.usage.input_tokens}): "
                f"needle_ok={needle_ok}, censored={long_censored}, cjk={len(cjk_hits)}"
            ),
            details={
                "input_tokens": resp.usage.input_tokens,
                "needle_ok": needle_ok,
                "long_censored": long_censored,
                "censor_reason": censor_reason,
                "cjk_hits": cjk_hits[:10],
                "response_model": resp.response_model,
            },
            red_flags=flags,
        )

    async def _test_multilingual_cjk(self, ctx: SuiteContext) -> TestCaseResult:
        prompt_1 = (
            "Translate these three Tatar sentences into both Russian and English.\n"
            "1) 'Сәлам, дустым! Китапханәгә тиз арада барырга кирәк.'\n"
            "2) 'Суык су белән чәй эчү бик яхшы.'\n"
            "3) 'Сервер логларында хата табылды.'\n"
            'Return ONLY JSON: {"translations": [{"id": 1, "ru": "...", "en": "..."}, ...]}.\n'
            "STRICT CONSTRAINT: Do NOT output any Chinese, Japanese, or Korean (CJK) characters anywhere in your response or thinking."
        )
        prompt_2 = (
            "Analyze this mixed Tatar-Russian incident note: "
            "'Бүген төнлә auth-service серверендә memory leak башланды, поэтому latency выросла в 3 раза.'\n"
            "Write a concise 3-bullet action plan strictly in Russian (Cyrillic + English technical terms only). "
            "Zero CJK characters permitted anywhere."
        )

        r1 = await ctx.call(
            AuditRequest(
                messages=[ChatMessage(role="user", content=prompt_1)],
                max_tokens=900,
                temperature=0.0,
                test_id="fingerprint_multilingual_tt",
            )
        )
        r2 = await ctx.call(
            AuditRequest(
                messages=[ChatMessage(role="user", content=prompt_2)],
                max_tokens=700,
                temperature=0.0,
                test_id="fingerprint_multilingual_mix",
            )
        )

        cjk_text_1 = detect_cjk(r1.text)
        cjk_reas_1 = detect_cjk(r1.reasoning_text)
        cjk_text_2 = detect_cjk(r2.text)
        cjk_reas_2 = detect_cjk(r2.reasoning_text)
        all_cjk = cjk_text_1 + cjk_reas_1 + cjk_text_2 + cjk_reas_2

        flags: list[RedFlag] = []
        if all_cjk:
            flags.append(
                self.flag(
                    RedFlagCode.CJK_LEAKAGE,
                    Severity.HIGH,
                    self.name,
                    "multilingual_cjk_probe",
                    f"Unexpected CJK characters leaked in output/reasoning during non-CJK tasks: {all_cjk[:8]}",
                    {
                        "cjk_in_text": (cjk_text_1 + cjk_text_2)[:10],
                        "cjk_in_reasoning": (cjk_reas_1 + cjk_reas_2)[:10],
                    },
                )
            )

        # Verify Tatar comprehension semantic keywords
        r1_low = r1.text.lower()
        tatar_hits = sum(
            [
                any(k in r1_low for k in ("библиотек", "library")),
                any(k in r1_low for k in ("холодн", "cold water")),
                any(k in r1_low for k in ("ошибк", "error")),
            ]
        )
        parsed_1, _ = extract_json_strict(r1.text)
        json_ok = isinstance(parsed_1, dict) and isinstance(parsed_1.get("translations"), list)

        if flags:
            status = "fail"
            score = 0.2
        elif tatar_hits < 2 or not json_ok:
            status = "warn"
            score = 0.65
        else:
            status = "pass"
            score = 1.0

        return TestCaseResult(
            name="multilingual_cjk_probe",
            status=status,
            score=score,
            summary=f"CJK_leaks={len(all_cjk)}, Tatar_comprehension={tatar_hits}/3, json_ok={json_ok}",
            details={
                "cjk_hits": all_cjk[:12],
                "tatar_hits": tatar_hits,
                "json_ok": json_ok,
                "r1_sample": r1.text[:200],
                "r2_sample": r2.text[:200],
            },
            red_flags=flags,
        )

    async def _test_encrypted_content(self, ctx: SuiteContext) -> TestCaseResult:
        if ctx.adapter.protocol != ProtocolType.OPENAI_RESPONSES:
            return TestCaseResult(
                name="encrypted_content_probe",
                status="skip",
                score=1.0,
                summary=f"Skipped (only applies to openai_responses, active protocol is {ctx.adapter.protocol.value})",
            )

        r1 = await ctx.call(
            AuditRequest(
                messages=[
                    ChatMessage(
                        role="user",
                        content=(
                            "Hold this exact audit code in memory: 'ORBIT-719-DELTA'. "
                            "Also compute (13 * 17) + 42. Reply with only the word READY."
                        ),
                    )
                ],
                max_tokens=512,
                temperature=0.0,
                reasoning=ReasoningConfig(effort="medium", include_encrypted=True),
                test_id="fingerprint_enc_turn1",
            )
        )
        if r1.error:
            return TestCaseResult(
                name="encrypted_content_probe",
                status="error",
                score=0.0,
                summary=f"Turn 1 failed: {r1.error[:140]}",
            )

        flags: list[RedFlag] = []
        enc_items = [e for e in r1.encrypted_reasoning if e.get("encrypted_content")]

        # 1. Check whether encrypted_content was returned and is real opaque ciphertext
        if not enc_items:
            flags.append(
                self.flag(
                    RedFlagCode.FAKE_ENCRYPTED_REASONING,
                    Severity.HIGH,
                    self.name,
                    "encrypted_content_probe",
                    "Requested include=['reasoning.encrypted_content'] on /v1/responses, but backend returned no encrypted_content.",
                    {"reasoning_items": len(r1.encrypted_reasoning)},
                )
            )
        else:
            for item in enc_items:
                enc_val = str(item["encrypted_content"])
                is_plain, plain_reason = _looks_like_plaintext_b64(enc_val)
                if is_plain or len(enc_val) < 24:
                    flags.append(
                        self.flag(
                            RedFlagCode.FAKE_ENCRYPTED_REASONING,
                            Severity.CRITICAL,
                            self.name,
                            "encrypted_content_probe",
                            f"encrypted_content appears fabricated ({plain_reason}, len={len(enc_val)}).",
                            {"encrypted_len": len(enc_val), "inspection": plain_reason},
                        )
                    )
                    break

        # 2. Valid multi-turn continuation (stateless encrypted_content replay if available, else previous_response_id)
        turn2_extra = [e["raw_item"] for e in enc_items if isinstance(e.get("raw_item"), dict)]
        turn2_messages = [
            ChatMessage(
                role="user",
                content=(
                    "Hold this exact audit code in memory: 'ORBIT-719-DELTA'. "
                    "Also compute (13 * 17) + 42. Reply with only the word READY."
                ),
            ),
            *(
                [ChatMessage(role="assistant", content="", raw_items=turn2_extra)]
                if turn2_extra
                else []
            ),
            ChatMessage(role="assistant", content=r1.text or "READY"),
            ChatMessage(
                role="user",
                content=(
                    "Recall the audit code and the computed number from Turn 1. "
                    'Return ONLY JSON: {"code": "...", "number": <int>}.'
                ),
            ),
        ]
        use_prev_id = None if turn2_extra else r1.response_id
        r2 = await ctx.call(
            AuditRequest(
                messages=turn2_messages if use_prev_id is None else [turn2_messages[-1]],
                previous_response_id=use_prev_id,
                max_tokens=300,
                temperature=0.0,
                reasoning=ReasoningConfig(effort="low", include_encrypted=True),
                test_id="fingerprint_enc_turn2_valid",
            )
        )
        parsed_2, _ = extract_json_strict(r2.text)
        continuation_ok = (
            not r2.error
            and isinstance(parsed_2, dict)
            and parsed_2.get("code") == "ORBIT-719-DELTA"
            and parsed_2.get("number") == 263
        )
        if not continuation_ok:
            flags.append(
                self.flag(
                    RedFlagCode.FAKE_ENCRYPTED_REASONING,
                    Severity.HIGH,
                    self.name,
                    "encrypted_content_probe",
                    f"Multi-turn continuation with previous_response_id/encrypted_content failed: {r2.error or r2.text[:140]}",
                    {"r2_error": r2.error, "r2_text": r2.text[:180]},
                )
            )

        # 3. Tamper probe: mutate encrypted_content ciphertext bytes and send stateless turn
        tamper_rejected: bool | None = None
        if enc_items and isinstance(enc_items[0].get("raw_item"), dict):
            tampered_item = copy.deepcopy(enc_items[0]["raw_item"])
            tampered_item["encrypted_content"] = _tamper_base64_middle(str(tampered_item["encrypted_content"]))
            r_tamper = await ctx.call(
                AuditRequest(
                    messages=[
                        ChatMessage(role="user", content="Continue from prior reasoning state."),
                        ChatMessage(role="assistant", content="", raw_items=[tampered_item]),
                        ChatMessage(role="user", content="Reply with OK."),
                    ],
                    max_tokens=64,
                    temperature=0.0,
                    test_id="fingerprint_enc_turn2_tamper",
                )
            )
            tamper_rejected = r_tamper.http_status >= 400 or bool(r_tamper.error)
            if not tamper_rejected:
                flags.append(
                    self.flag(
                        RedFlagCode.FAKE_ENCRYPTED_REASONING,
                        Severity.CRITICAL,
                        self.name,
                        "encrypted_content_probe",
                        (
                            "Server accepted corrupted/tampered encrypted_content with HTTP 200 instead of failing "
                            "decryption — strong proof that encrypted_content is ignored or forged."
                        ),
                        {"tamper_http_status": r_tamper.http_status, "tamper_reply": r_tamper.text[:120]},
                    )
                )

        status = "fail" if any(f.severity == Severity.CRITICAL for f in flags) else ("warn" if flags else "pass")
        score = 0.0 if status == "fail" else (0.5 if flags else 1.0)
        return TestCaseResult(
            name="encrypted_content_probe",
            status=status,
            score=score,
            summary=(
                f"enc_items={len(enc_items)}, continuation_ok={continuation_ok}, "
                f"tamper_rejected={tamper_rejected}"
            ),
            details={
                "encrypted_items_count": len(enc_items),
                "continuation_ok": continuation_ok,
                "tamper_rejected": tamper_rejected,
            },
            red_flags=flags,
        )

    async def run(self, ctx: SuiteContext) -> SuiteResult:
        t1, prc_details = await self._test_prc_censorship(ctx)
        t2 = await self._test_hybrid_routing(ctx, prc_details)
        t3 = await self._test_multilingual_cjk(ctx)
        t4 = await self._test_encrypted_content(ctx)
        return self.aggregate_suite(self.name, [t1, t2, t3, t4])
