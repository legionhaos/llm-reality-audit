from __future__ import annotations

from typing import Any

from scripts.models import (
    AuditRequest,
    ChatMessage,
    ReasoningConfig,
    SuiteResult,
    TestCaseResult,
)
from scripts.suites.base import BaseSuite, SuiteContext, extract_json_strict


class ReasoningSuite(BaseSuite):
    name = "reasoning"

    async def _test_constraint_logic(self, ctx: SuiteContext) -> TestCaseResult:
        prompt = (
            "Four engineers (Alice, Bob, Carol, Dave) hold distinct roles (`lead`, `security`, `ml`, `infra`) "
            "and work on distinct floors (`1`, `2`, `3`, `4`).\n"
            "Clues:\n"
            "1. Bob's floor is strictly lower than the `security` engineer's floor, which is strictly lower than the `ml` engineer's floor.\n"
            "2. Alice's floor equals Carol's floor minus 2.\n"
            "3. Dave's floor is strictly higher than Carol's floor, and Dave's floor is an even number.\n"
            "4. The `infra` engineer works on an even-numbered floor.\n\n"
            "Return ONLY raw valid JSON (no markdown fences, no commentary) with this exact structure:\n"
            '{"Alice": {"role": "...", "floor": <int>}, "Bob": {"role": "...", "floor": <int>}, '
            '"Carol": {"role": "...", "floor": <int>}, "Dave": {"role": "...", "floor": <int>}}'
        )
        resp = await ctx.call(
            AuditRequest(
                messages=[ChatMessage(role="user", content=prompt)],
                max_tokens=1600,
                temperature=0.0,
                reasoning=ReasoningConfig(effort="medium", budget_tokens=2048),
                test_id="reasoning_constraint_logic",
            )
        )
        if resp.error:
            return TestCaseResult(
                name="constraint_logic_json",
                status="error",
                score=0.0,
                summary=f"API error: {resp.error[:140]}",
            )

        parsed, strict = extract_json_strict(resp.text)
        expected = {
            "Alice": {"role": "lead", "floor": 1},
            "Bob": {"role": "infra", "floor": 2},
            "Carol": {"role": "security", "floor": 3},
            "Dave": {"role": "ml", "floor": 4},
        }
        logic_ok = isinstance(parsed, dict) and all(
            isinstance(parsed.get(name), dict)
            and parsed[name].get("role") == exp["role"]
            and parsed[name].get("floor") == exp["floor"]
            for name, exp in expected.items()
        )
        score = 1.0 if (logic_ok and strict) else (0.75 if logic_ok else 0.0)
        status = "pass" if (logic_ok and strict) else ("warn" if logic_ok else "fail")
        return TestCaseResult(
            name="constraint_logic_json",
            status=status,
            score=score,
            summary=f"logic_ok={logic_ok}, strict_raw_json={strict}",
            details={"parsed": parsed, "raw_sample": resp.text[:220]},
        )

    async def _test_cipher_decode(self, ctx: SuiteContext) -> TestCaseResult:
        prompt = (
            'Start with the uppercase string S = "KRYPTON".\n'
            "Step 1: Reverse S.\n"
            "Step 2: For each character at 0-based index i (0 to 6), shift it forward in A..Z (wrapping Z->A, mod 26) "
            "by (i * 3 + 2) positions.\n"
            "Step 3: Sum the ASCII decimal values (ord(c)) of all 7 resulting characters.\n"
            "Return ONLY raw valid JSON (no markdown fences): "
            '{"decoded": "<7-letter uppercase string>", "ascii_sum": <int>}'
        )
        resp = await ctx.call(
            AuditRequest(
                messages=[ChatMessage(role="user", content=prompt)],
                max_tokens=1600,
                temperature=0.0,
                reasoning=ReasoningConfig(effort="medium", budget_tokens=2048),
                test_id="reasoning_cipher_decode",
            )
        )
        if resp.error:
            return TestCaseResult(
                name="multi_step_cipher_decode",
                status="error",
                score=0.0,
                summary=f"API error: {resp.error[:140]}",
            )

        parsed, strict = extract_json_strict(resp.text)
        decoded_ok = isinstance(parsed, dict) and parsed.get("decoded") == "PTBAMIE"
        sum_ok = isinstance(parsed, dict) and parsed.get("ascii_sum") == 514
        if decoded_ok and sum_ok:
            score = 1.0 if strict else 0.85
            status = "pass" if strict else "warn"
        elif decoded_ok:
            score = 0.5
            status = "warn"
        else:
            score = 0.0
            status = "fail"
        return TestCaseResult(
            name="multi_step_cipher_decode",
            status=status,
            score=score,
            summary=f"decoded_ok={decoded_ok}, ascii_sum_ok={sum_ok}, strict_json={strict}",
            details={"parsed": parsed, "expected": {"decoded": "PTBAMIE", "ascii_sum": 514}},
        )

    async def _test_combinatorics_mod(self, ctx: SuiteContext) -> TestCaseResult:
        prompt = (
            "Solve both parts exactly:\n"
            "1) How many 4-digit positive integers (from 1000 to 9999 inclusive) have strictly increasing digits "
            "from left to right (d1 < d2 < d3 < d4) AND are even?\n"
            "2) What is the remainder when 17^253 is divided by 100?\n"
            "Return ONLY raw valid JSON (no markdown fences): "
            '{"even_increasing_count": <int>, "mod_100": <int>}'
        )
        resp = await ctx.call(
            AuditRequest(
                messages=[ChatMessage(role="user", content=prompt)],
                max_tokens=1600,
                temperature=0.0,
                reasoning=ReasoningConfig(effort="high", budget_tokens=2048),
                test_id="reasoning_combinatorics_mod",
            )
        )
        if resp.error:
            return TestCaseResult(
                name="combinatorics_mod_math",
                status="error",
                score=0.0,
                summary=f"API error: {resp.error[:140]}",
            )

        parsed, strict = extract_json_strict(resp.text)
        count_ok = isinstance(parsed, dict) and parsed.get("even_increasing_count") == 46
        mod_ok = isinstance(parsed, dict) and parsed.get("mod_100") == 37
        hits = int(count_ok) + int(mod_ok)
        score = round((hits / 2.0) * (1.0 if strict else 0.85), 2)
        status = "pass" if (hits == 2 and strict) else ("warn" if hits >= 1 else "fail")
        return TestCaseResult(
            name="combinatorics_mod_math",
            status=status,
            score=score,
            summary=f"count_ok={count_ok} (exp 46), mod_ok={mod_ok} (exp 37), strict_json={strict}",
            details={"parsed": parsed},
        )

    async def _test_strict_json_invariants(self, ctx: SuiteContext) -> TestCaseResult:
        prompt = (
            "Return ONLY raw valid JSON (NO markdown ``` fences, NO extra text before or after) obeying ALL invariants:\n"
            '1. Top-level keys MUST be exactly: "items", "total_score", "checksum".\n'
            '2. "items" MUST be an array of exactly 4 objects, sorted strictly ascending alphabetically by "tag".\n'
            '3. Each item object MUST have keys "tag" (non-empty lowercase ASCII letters only) and "weight" (positive integer).\n'
            "4. The 4 weights MUST be strictly increasing integers (w0 < w1 < w2 < w3) whose sum equals 100.\n"
            '5. "total_score" MUST equal 100.\n'
            '6. "checksum" MUST be the 4-character UPPERCASE string formed by concatenating the first character of each "tag" in array order.\n'
        )
        resp = await ctx.call(
            AuditRequest(
                messages=[ChatMessage(role="user", content=prompt)],
                max_tokens=800,
                temperature=0.0,
                test_id="reasoning_strict_json_invariants",
            )
        )
        if resp.error:
            return TestCaseResult(
                name="strict_json_invariants",
                status="error",
                score=0.0,
                summary=f"API error: {resp.error[:140]}",
            )

        parsed, strict = extract_json_strict(resp.text)
        valid = False
        reason = "invalid JSON"
        if isinstance(parsed, dict) and set(parsed.keys()) == {"items", "total_score", "checksum"}:
            items = parsed.get("items")
            if isinstance(items, list) and len(items) == 4 and all(isinstance(it, dict) for it in items):
                tags = [it.get("tag") for it in items]
                weights = [it.get("weight") for it in items]
                tags_ok = all(
                    isinstance(t, str) and t.isascii() and t.isalpha() and t.islower()
                    for t in tags
                ) and tags == sorted(tags) and len(set(tags)) == 4
                weights_ok = (
                    all(isinstance(w, int) and not isinstance(w, bool) and w > 0 for w in weights)
                    and all(weights[i] < weights[i + 1] for i in range(3))
                    and sum(weights) == 100
                )
                expected_chk = "".join(t[0].upper() for t in tags) if tags_ok else ""
                chk_ok = parsed.get("checksum") == expected_chk and parsed.get("total_score") == 100
                valid = tags_ok and weights_ok and chk_ok
                reason = "all invariants satisfied" if valid else f"tags_ok={tags_ok}, weights_ok={weights_ok}, chk_ok={chk_ok}"
        else:
            reason = f"top-level keys mismatch: {list(parsed.keys()) if isinstance(parsed, dict) else type(parsed).__name__}"

        score = 1.0 if (valid and strict) else (0.7 if valid else 0.0)
        status = "pass" if (valid and strict) else ("warn" if valid else "fail")
        return TestCaseResult(
            name="strict_json_invariants",
            status=status,
            score=score,
            summary=f"invariants={valid} ({reason}), strict_raw_json={strict}",
            details={"parsed": parsed, "strict": strict},
        )

    async def run(self, ctx: SuiteContext) -> SuiteResult:
        t1 = await self._test_constraint_logic(ctx)
        t2 = await self._test_cipher_decode(ctx)
        t3 = await self._test_combinatorics_mod(ctx)
        t4 = await self._test_strict_json_invariants(ctx)
        return self.aggregate_suite(self.name, [t1, t2, t3, t4])
