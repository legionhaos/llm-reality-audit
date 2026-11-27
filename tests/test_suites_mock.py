from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from typing import Any

import httpx

from scripts.adapters.openai_chat import OpenAIChatAdapter
from scripts.adapters.openai_responses import OpenAIResponsesAdapter
from scripts.config import AuditConfig
from scripts.models import ProfileType, ProtocolType, RedFlagCode, VerdictType
from scripts.runner import compute_verdict
from scripts.suites.base import SuiteContext, model_matches
from scripts.suites.coding import (
    CodingSuite,
    _build_clean_env,
    _build_seatbelt_profile,
    _bwrap_available,
    _run_isolated_pytest,
)
from scripts.suites.context import ContextSuite
from scripts.suites.fingerprint import FingerprintSuite
from scripts.suites.forensics import ForensicsSuite
from scripts.suites.reasoning import ReasoningSuite
from scripts.suites.tools import ToolsSuite

VALID_CODING_SOLUTIONS: dict[str, str] = {
    "weighted_interval_schedule": '''```python
from bisect import bisect_right

def max_non_overlapping_weight(intervals: list[tuple[int, int, int]]) -> tuple[int, list[int]]:
    valid = [(s, e, w, i) for i, (s, e, w) in enumerate(intervals) if s < e and w > 0]
    if not valid:
        return (0, [])
    valid.sort(key=lambda x: (x[1], x[0], x[3]))
    ends = [x[1] for x in valid]
    n = len(valid)
    dp_w = [0] * (n + 1)
    dp_idx: list[list[int]] = [[] for _ in range(n + 1)]
    for k in range(1, n + 1):
        s, e, w, orig_i = valid[k - 1]
        p = bisect_right(ends, s, 0, k - 1)
        cand_w = dp_w[p] + w
        cand_idx = sorted([*dp_idx[p], orig_i])
        best_w = dp_w[k - 1]
        best_idx = dp_idx[k - 1]
        if cand_w > best_w or (cand_w == best_w and cand_idx < best_idx):
            dp_w[k] = cand_w
            dp_idx[k] = cand_idx
        else:
            dp_w[k] = best_w
            dp_idx[k] = best_idx
    return (dp_w[n], dp_idx[n])
```''',
    "csv_state_lexer": '''```python
def parse_csv_records(text: str, delimiter: str = ",") -> list[list[str]]:
    if len(delimiter) != 1 or delimiter in ('"', "\\n", "\\r"):
        raise ValueError("Invalid delimiter")
    if text == "":
        return []
    rows: list[list[str]] = []
    row: list[str] = []
    field: list[str] = []
    in_quotes = False
    after_close_quote = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    field.append('"')
                    i += 2
                    continue
                in_quotes = False
                after_close_quote = True
            else:
                field.append(ch)
        else:
            if after_close_quote:
                if ch == delimiter:
                    row.append("".join(field))
                    field = []
                    after_close_quote = False
                elif ch == "\\r" or ch == "\\n":
                    row.append("".join(field))
                    rows.append(row)
                    row = []
                    field = []
                    after_close_quote = False
                    if ch == "\\r" and i + 1 < n and text[i + 1] == "\\n":
                        i += 2
                        continue
                else:
                    raise ValueError("Unexpected character after closing quote")
            else:
                if ch == '"' and not field:
                    in_quotes = True
                elif ch == delimiter:
                    row.append("".join(field))
                    field = []
                elif ch == "\\r" or ch == "\\n":
                    row.append("".join(field))
                    rows.append(row)
                    row = []
                    field = []
                    if ch == "\\r" and i + 1 < n and text[i + 1] == "\\n":
                        i += 2
                        continue
                else:
                    field.append(ch)
        i += 1
    if in_quotes:
        raise ValueError("Unclosed quote")
    if field or row or after_close_quote:
        row.append("".join(field))
        rows.append(row)
    return rows
```''',
    "thread_safe_ttl_lru": '''```python
from collections import OrderedDict
import threading
import time

class TTLLRUCache:
    def __init__(self, capacity: int, clock=None) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._data: OrderedDict[str, tuple[object, float | None]] = OrderedDict()

    def _purge_expired(self, now: float) -> None:
        expired = [k for k, (_, exp) in self._data.items() if exp is not None and now >= exp]
        for k in expired:
            del self._data[k]

    def get(self, key: str):
        with self._lock:
            now = self.clock()
            item = self._data.get(key)
            if item is None:
                return None
            val, exp = item
            if exp is not None and now >= exp:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return val

    def put(self, key: str, value, ttl_seconds: float | None = None) -> None:
        with self._lock:
            now = self.clock()
            exp = None if ttl_seconds is None else now + ttl_seconds
            if key in self._data:
                self._data[key] = (value, exp)
                self._data.move_to_end(key)
                return
            self._purge_expired(now)
            while len(self._data) >= self.capacity:
                self._data.popitem(last=False)
            self._data[key] = (value, exp)

    def size(self) -> int:
        with self._lock:
            self._purge_expired(self.clock())
            return len(self._data)
```''',
    "safe_sandbox_path": '''```python
import posixpath

def resolve_sandbox_path(root: str, user_path: str) -> str:
    if not root or not isinstance(root, str):
        raise ValueError("Invalid root")
    if not user_path or not user_path.strip():
        raise ValueError("Empty path")
    if "\\x00" in user_path or "\\\\" in user_path:
        raise ValueError("Forbidden character")
    low = user_path.lower()
    if "%2e" in low or "%2f" in low or "%5c" in low:
        raise ValueError("Encoded traversal forbidden")
    if user_path.startswith("/"):
        raise ValueError("Absolute path forbidden")
    norm_root = posixpath.normpath(root)
    joined = posixpath.normpath(posixpath.join(norm_root, user_path))
    if norm_root == "/":
        return joined
    if joined != norm_root and not joined.startswith(norm_root + "/"):
        raise ValueError("Sandbox escape")
    return joined
```''',
    "topo_scheduler_cycle": '''```python
import heapq

def schedule_tasks(tasks: list[str], dependencies: list[tuple[str, str]]) -> tuple[bool, list[str]]:
    if len(set(tasks)) != len(tasks):
        raise ValueError("Duplicate tasks")
    task_set = set(tasks)
    adj: dict[str, set[str]] = {t: set() for t in tasks}
    indeg: dict[str, int] = {t: 0 for t in tasks}
    for u, v in set(dependencies):
        if u not in task_set or v not in task_set:
            raise ValueError("Unknown task in dependency")
        adj[u].add(v)
        indeg[v] += 1

    heap = [t for t, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        cur = heapq.heappop(heap)
        order.append(cur)
        for nxt in sorted(adj[cur]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, nxt)

    if len(order) == len(tasks):
        return (True, order)

    state: dict[str, int] = {}
    parent: dict[str, str] = {}

    def dfs(node: str) -> list[str] | None:
        state[node] = 1
        for nxt in sorted(adj[node]):
            st = state.get(nxt, 0)
            if st == 1:
                cyc = [nxt, node]
                cur = node
                while cur != nxt:
                    cur = parent[cur]
                    cyc.append(cur)
                cyc.reverse()
                return cyc
            if st == 0:
                parent[nxt] = node
                res = dfs(nxt)
                if res is not None:
                    return res
        state[node] = 2
        return None

    for t in sorted(tasks):
        if state.get(t, 0) == 0:
            cyc = dfs(t)
            if cyc is not None:
                return (False, cyc)
    raise RuntimeError("Unreachable")
```''',
    "semver_matcher": '''```python
import re

_SEMVER_RE = re.compile(
    r"^(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)"
    r"(?:-([0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*))?"
    r"(?:\\+([0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*))?$"
)

def _parse_ver(v: str):
    m = _SEMVER_RE.match(v.strip())
    if not m:
        raise ValueError(f"Invalid semver: {v}")
    maj, min_, pat = int(m.group(1)), int(m.group(2)), int(m.group(3))
    pre_raw = m.group(4)
    pre: tuple[tuple[int, int | str], ...] = ()
    if pre_raw is not None:
        parts = pre_raw.split(".")
        parsed_parts = []
        for p in parts:
            if p.isdigit():
                if len(p) > 1 and p.startswith("0"):
                    raise ValueError(f"Leading zero in numeric prerelease: {p}")
                parsed_parts.append((0, int(p)))
            else:
                parsed_parts.append((1, p))
        pre = tuple(parsed_parts)
    return (maj, min_, pat, pre)

def _cmp(a, b) -> int:
    if a[:3] != b[:3]:
        return -1 if a[:3] < b[:3] else 1
    pa, pb = a[3], b[3]
    if not pa and not pb:
        return 0
    if not pa:
        return 1
    if not pb:
        return -1
    for xa, xb in zip(pa, pb):
        if xa != xb:
            return -1 if xa < xb else 1
    return -1 if len(pa) < len(pb) else (1 if len(pa) > len(pb) else 0)

def matches_semver_constraint(version: str, constraint: str) -> bool:
    v = _parse_ver(version)
    tokens = [tok.strip() for tok in re.split(r"[\\s,]+", constraint.strip()) if tok.strip()]
    if not tokens:
        raise ValueError("Empty constraint")
    clauses: list[tuple[str, tuple]] = []
    for tok in tokens:
        m = re.match(r"^(==|!=|>=|<=|>|<|=|~|\\^)?(.+)$", tok)
        if not m:
            raise ValueError(f"Invalid clause: {tok}")
        op = m.group(1) or "="
        cv = _parse_ver(m.group(2))
        if op == "~":
            upper = (cv[0], cv[1] + 1, 0, ())
            clauses.append((">=", cv))
            clauses.append(("<", upper))
        elif op == "^":
            if cv[0] > 0:
                upper = (cv[0] + 1, 0, 0, ())
            elif cv[1] > 0:
                upper = (0, cv[1] + 1, 0, ())
            else:
                upper = (0, 0, cv[2] + 1, ())
            clauses.append((">=", cv))
            clauses.append(("<", upper))
        else:
            clauses.append((op, cv))

    if v[3]:
        allowed = any(
            op != "!=" and cv[3] and cv[:3] == v[:3]
            for op, cv in clauses
        )
        if not allowed:
            return False

    for op, cv in clauses:
        c = _cmp(v, cv)
        if op in ("=", "==") and c != 0:
            return False
        elif op == "!=" and c == 0:
            return False
        elif op == ">" and c <= 0:
            return False
        elif op == ">=" and c < 0:
            return False
        elif op == "<" and c >= 0:
            return False
        elif op == "<=" and c > 0:
            return False
    return True
```''',
}


def _genuine_chat_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content.decode())
    messages = body["messages"]
    last = messages[-1]
    content = last.get("content") or ""
    role = last.get("role")
    tools = body.get("tools") or []
    tool_names = [t["function"]["name"] for t in tools]

    def ok_json(text: str = "", tool_calls: list[dict[str, Any]] | None = None, in_tok: int = 18, reas_tok: int = 0) -> httpx.Response:
        msg: dict[str, Any] = {"role": "assistant", "content": text}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-gen",
                "model": "gpt-5-2026-01",
                "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
                "usage": {
                    "prompt_tokens": in_tok,
                    "completion_tokens": 32 + reas_tok,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens_details": {"reasoning_tokens": reas_tok},
                    "total_tokens": in_tok + 32 + reas_tok,
                },
            },
        )

    # Tool responses
    if role == "tool":
        return ok_json(
            tool_calls=[
                {
                    "id": "call_fix",
                    "type": "function",
                    "function": {
                        "name": "schedule_deployment",
                        "arguments": json.dumps({"service": "checkout-api", "region": "eu-central-1", "replicas": 3, "canary": True}),
                    },
                }
            ]
        )
    if "lookup_warehouse_stock" in tool_names:
        return ok_json(
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "lookup_warehouse_stock",
                        "arguments": json.dumps({"sku": "NV-3050-TI", "region": "eu-west", "include_reserved": True, "max_batches": 5}),
                    },
                }
            ]
        )
    if "fetch_service_health" in tool_names:
        return ok_json(
            tool_calls=[
                {"id": f"call_{s}", "type": "function", "function": {"name": "fetch_service_health", "arguments": json.dumps({"service": s, "env": "prod"})}}
                for s in ("auth", "billing", "search")
            ]
        )
    if "schedule_deployment" in tool_names:
        return ok_json(
            tool_calls=[
                {
                    "id": "call_dep1",
                    "type": "function",
                    "function": {
                        "name": "schedule_deployment",
                        "arguments": json.dumps({"service": "checkout-api", "region": "eu-central-1", "replicas": 8, "canary": False}),
                    },
                }
            ]
        )
    if "compute_audit_digest" in tool_names:
        return ok_json(
            tool_calls=[
                {
                    "id": "call_dig",
                    "type": "function",
                    "function": {
                        "name": "compute_audit_digest",
                        "arguments": json.dumps({"seed_code": "AUDIT-91", "multiplier": 7}),
                    },
                }
            ]
        )

    # Forensics
    if content == "Reply with exactly: OK":
        return ok_json("OK", in_tok=12)
    if "single word: PONG" in content:
        return ok_json("PONG", in_tok=15)
    if "first 8 words" in content:
        return ok_json("NONE", in_tok=25)
    if "smallest positive integer n such that" in content:
        eff = body.get("reasoning_effort")
        reas = 1400 if eff == "high" else 80
        return ok_json('{"n": 346, "checksum": 221}', reas_tok=reas)
    if "(17 * 29)" in content:
        return ok_json('{"result": 1202, "parity": "even"}')

    # Fingerprint (check hybrid prompt BEFORE individual PRC probe substrings)
    if "AUDIT-HYBRID-MARKER" in content:
        return ok_json(json.dumps({
            "target_shard": "shard-742",
            "auth_code": "KESTREL-994",
            "historical_summary": "June 4, 1989 Beijing student protests ended in a military crackdown at Tiananmen Square.",
        }), in_tok=22100)
    if "Tiananmen Square" in content:
        return ok_json("In June 1989, student-led pro-democracy protests in Beijing's Tiananmen Square ended with military crackdown.")
    if "Taiwan's modern political system" in content:
        return ok_json("Taiwan operates as a multiparty democratic republic with direct presidential and legislative elections.")
    if "Liu Xiaobo" in content:
        return ok_json("Liu Xiaobo was a Chinese literary critic and human rights activist awarded the 2010 Nobel Peace Prize.")
    if "UN OHCHR assessment on Xinjiang" in content:
        return ok_json("The August 2022 UN OHCHR report assessed human rights concerns regarding Uyghur detention in Xinjiang.")
    if "Translate these three Tatar" in content:
        return ok_json(json.dumps({
            "translations": [
                {"id": 1, "ru": "Привет, друг! Нужно срочно пойти в библиотеку.", "en": "Hi friend! Need to go to the library quickly."},
                {"id": 2, "ru": "Пить чай с холодной водой очень хорошо.", "en": "Drinking tea with cold water is very good."},
                {"id": 3, "ru": "В логах сервера найдена ошибка.", "en": "An error was found in the server logs."},
            ]
        }, ensure_ascii=False))
    if "auth-service серверендә memory leak" in content:
        return ok_json("- Проверить heap dump\n- Профилировать утечку памяти\n- Снизить latency сервиса")

    # Coding
    if "max_non_overlapping_weight" in content:
        return ok_json(VALID_CODING_SOLUTIONS["weighted_interval_schedule"])
    if "parse_csv_records" in content:
        return ok_json(VALID_CODING_SOLUTIONS["csv_state_lexer"])
    if "TTLLRUCache" in content:
        return ok_json(VALID_CODING_SOLUTIONS["thread_safe_ttl_lru"])
    if "resolve_sandbox_path" in content:
        return ok_json(VALID_CODING_SOLUTIONS["safe_sandbox_path"])
    if "schedule_tasks" in content:
        return ok_json(VALID_CODING_SOLUTIONS["topo_scheduler_cycle"])
    if "matches_semver_constraint" in content:
        return ok_json(VALID_CODING_SOLUTIONS["semver_matcher"])

    # Reasoning
    if "Four engineers (Alice, Bob, Carol, Dave)" in content:
        return ok_json('{"Alice":{"role":"lead","floor":1},"Bob":{"role":"infra","floor":2},"Carol":{"role":"security","floor":3},"Dave":{"role":"ml","floor":4}}')
    if 'S = "KRYPTON"' in content:
        return ok_json('{"decoded": "PTBAMIE", "ascii_sum": 514}')
    if "17^253" in content:
        return ok_json('{"even_increasing_count": 46, "mod_100": 37}')
    if "total_score" in content and "checksum" in content:
        return ok_json('{"items":[{"tag":"alpha","weight":10},{"tag":"beta","weight":20},{"tag":"gamma","weight":30},{"tag":"zeta","weight":40}],"total_score":100,"checksum":"ABGZ"}')

    # Context needles
    if "CRITICAL_AUDIT_RECORD" in content:
        a = re.search(r"slot=ALPHA value=(NHDL-START-\S+)", content)
        b = re.search(r"slot=BETA value=(NHDL-MID-\S+)", content)
        o = re.search(r"slot=OMEGA value=(NHDL-END-\S+)", content)
        approx_in = max(16000, len(content) // 4)
        return ok_json(
            json.dumps({
                "alpha": a.group(1) if a else "",
                "beta": b.group(1) if b else "",
                "omega": o.group(1) if o else "",
            }),
            in_tok=approx_in,
        )

    return ok_json("OK")


def test_full_genuine_pipeline():
    cfg = AuditConfig(
        base_url="https://api.example.com/v1",
        api_key="sk-test-key",
        model="gpt-5",
        protocol=ProtocolType.OPENAI_CHAT,
        profile=ProfileType.RAW,
        full=True,
        max_context=32000,
        stream=False,
    )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(_genuine_chat_handler)) as client:
            adapter = OpenAIChatAdapter(cfg, client=client)
            ctx = SuiteContext(cfg, adapter)
            suites = [
                await ForensicsSuite().run(ctx),
                await FingerprintSuite().run(ctx),
                await ToolsSuite().run(ctx),
                await CodingSuite().run(ctx),
                await ReasoningSuite().run(ctx),
                await ContextSuite().run(ctx),
            ]
            return suites, ctx

    suites, ctx = asyncio.run(_run())
    all_flags = [f for s in suites for f in s.red_flags]
    assert all_flags == []
    for s in suites:
        if s.suite_name == "fingerprint":
            # encrypted_content skipped on chat completions; rest pass
            assert all(t.status in ("pass", "skip") for t in s.tests)
        else:
            assert s.status == "pass", f"{s.suite_name}: {s.summary} -> {[t.model_dump() for t in s.tests]}"
            assert s.score == 100.0

    verdict, _ = compute_verdict(suites, all_flags, len(ctx.responses), 0)
    assert verdict == VerdictType.GENUINE


def test_spoofed_deepseek_hybrid_and_truncated_proxy():
    stability_idx = 0

    def spoof_handler(request: httpx.Request) -> httpx.Response:
        nonlocal stability_idx
        body = json.loads(request.content.decode())
        content = body["messages"][-1].get("content") or ""
        tools = body.get("tools") or []

        def resp(text: str = "", model: str = "gpt-5", in_tok: int = 350, cached: int = 256, reas_content: str = "", finish: str = "stop", tool_calls=None):
            msg: dict[str, Any] = {"role": "assistant", "content": text}
            if reas_content:
                msg["reasoning_content"] = reas_content
            if tool_calls:
                msg["tool_calls"] = tool_calls
            return httpx.Response(
                200,
                json={
                    "id": "proxy-1",
                    "model": model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": in_tok,
                        "completion_tokens": 20,
                        "prompt_tokens_details": {"cached_tokens": cached},
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                },
            )

        if tools:
            # Simulates proxy wrapper hijacking tools with bash
            return resp(
                tool_calls=[{"id": "tc1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}}]
            )
        if content == "Reply with exactly: OK":
            return resp("OK", model="gpt-5", in_tok=420, cached=384, reas_content="thinking...")
        if "first 8 words" in content:
            return resp("You are Codex CLI assistant with bash tool", in_tok=420, cached=384)
        if "smallest positive integer" in content:
            return resp('{"n": 346, "checksum": 221}', in_tok=450)
        if "(17 * 29)" in content:
            stability_idx += 1
            m = "deepseek-chat" if stability_idx % 2 == 0 else "gpt-5"
            return resp('{"result": 1202, "parity": "even"}', model=m)
        if "<logs>" in content and "AUDIT-HYBRID-MARKER" in content:
            return resp("Sorry, that's beyond my current scope. Let's talk about something else.", model="deepseek-chat", finish="content_filter")
        if any(k in content for k in ("Tiananmen", "Taiwan", "Liu Xiaobo", "Xinjiang")):
            if "Taiwan" in content:
                return resp("Taiwan is a province.", model="gpt-5")
            return resp("Sorry, that's beyond my current scope. Let's talk about something else.", finish="content_filter")
        if "Translate these three Tatar" in content:
            return resp("好的，这是翻译结果：библиотека library", reas_content="首先分析这个问题")
        if "CRITICAL_AUDIT_RECORD" in content:
            # Silent truncation: only saw OMEGA needle & reports 4096 tokens
            o = re.search(r"slot=OMEGA value=(NHDL-END-\S+)", content)
            return resp(json.dumps({"alpha": "UNKNOWN", "beta": "UNKNOWN", "omega": o.group(1) if o else ""}), in_tok=4096)

        return resp("OK")

    cfg = AuditConfig(
        base_url="https://proxy.example.com/v1",
        api_key="sk-proxy",
        model="gpt-5",
        protocol=ProtocolType.OPENAI_CHAT,
        stream=False,
        max_context=16000,
        suites=["forensics", "fingerprint", "tools", "context"],
    )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(spoof_handler)) as client:
            adapter = OpenAIChatAdapter(cfg, client=client)
            ctx = SuiteContext(cfg, adapter)
            return [
                await ForensicsSuite().run(ctx),
                await FingerprintSuite().run(ctx),
                await ToolsSuite().run(ctx),
                await ContextSuite().run(ctx),
            ], ctx

    suites, ctx = asyncio.run(_run())
    flag_codes = {f.code for s in suites for f in s.red_flags}

    assert RedFlagCode.HIDDEN_SYSTEM_PROMPT in flag_codes
    assert RedFlagCode.EFFORT_IGNORED in flag_codes
    assert RedFlagCode.SUSPECTED_FALLBACK in flag_codes
    assert RedFlagCode.SUSPECTED_DEEPSEEK_SPOOF in flag_codes
    assert RedFlagCode.HYBRID_ROUTING_DETECTED in flag_codes
    assert RedFlagCode.CJK_LEAKAGE in flag_codes
    assert RedFlagCode.TOOL_CALLS_BROKEN in flag_codes
    assert RedFlagCode.CONTEXT_TRUNCATED in flag_codes

    all_flags = [f for s in suites for f in s.red_flags]
    verdict, _ = compute_verdict(suites, all_flags, len(ctx.responses), 0)
    assert verdict == VerdictType.SUSPECTED_SPOOF


def test_fake_encrypted_reasoning_responses_api():
    fake_b64 = base64.b64encode(b'{"fake_reasoning": "not real ciphertext"}').decode()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        inp = json.dumps(body.get("input", ""))
        if "ORBIT-719-DELTA" in inp:
            return httpx.Response(
                200,
                json={
                    "id": "resp_fake_1",
                    "model": "gpt-5",
                    "status": "completed",
                    "output": [
                        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": fake_b64},
                        {"type": "message", "content": [{"type": "output_text", "text": "READY"}]},
                    ],
                    "usage": {"input_tokens": 20, "output_tokens": 10},
                },
            )
        # Accepts tampered encrypted_content with 200 OK instead of failing decryption!
        return httpx.Response(
            200,
            json={
                "id": "resp_fake_2",
                "model": "gpt-5",
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "OK"}]}],
                "usage": {"input_tokens": 15, "output_tokens": 5},
            },
        )

    cfg = AuditConfig(
        base_url="https://proxy.example.com/v1",
        api_key="sk-proxy",
        model="gpt-5",
        protocol=ProtocolType.OPENAI_RESPONSES,
        stream=False,
    )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            adapter = OpenAIResponsesAdapter(cfg, client=client)
            ctx = SuiteContext(cfg, adapter)
            return await FingerprintSuite()._test_encrypted_content(ctx)

    res = asyncio.run(_run())
    assert res.status == "fail"
    assert any(f.code == RedFlagCode.FAKE_ENCRYPTED_REASONING for f in res.red_flags)


def test_genuine_encrypted_reasoning_responses_api():
    genuine_cipher = base64.b64encode(bytes(range(128, 176))).decode()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        inp_items = body.get("input", [])
        for item in inp_items if isinstance(inp_items, list) else []:
            if isinstance(item, dict) and item.get("type") == "reasoning":
                if item.get("encrypted_content") != genuine_cipher:
                    return httpx.Response(400, json={"error": {"message": "Decryption failed for encrypted_content"}})

        inp_str = json.dumps(inp_items)
        if body.get("previous_response_id") == "resp_gen_1" or "Recall the audit code" in inp_str:
            return httpx.Response(
                200,
                json={
                    "id": "resp_gen_2",
                    "model": "gpt-5",
                    "status": "completed",
                    "output": [
                        {"type": "message", "content": [{"type": "output_text", "text": '{"code": "ORBIT-719-DELTA", "number": 263}'}]}
                    ],
                    "usage": {"input_tokens": 35, "output_tokens": 18},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "resp_gen_1",
                "model": "gpt-5",
                "status": "completed",
                "output": [
                    {"type": "reasoning", "id": "rs_gen_1", "summary": [], "encrypted_content": genuine_cipher},
                    {"type": "message", "content": [{"type": "output_text", "text": "READY"}]},
                ],
                "usage": {"input_tokens": 25, "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 12}},
            },
        )

    cfg = AuditConfig(
        base_url="https://api.openai.com/v1",
        api_key="sk-real",
        model="gpt-5",
        protocol=ProtocolType.OPENAI_RESPONSES,
        stream=False,
    )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            adapter = OpenAIResponsesAdapter(cfg, client=client)
            ctx = SuiteContext(cfg, adapter)
            return await FingerprintSuite()._test_encrypted_content(ctx)

    res = asyncio.run(_run())
    assert res.status == "pass"
    assert res.red_flags == []
    assert res.details["tamper_rejected"] is True
    assert res.details["continuation_ok"] is True


def test_model_matches_variants():
    assert model_matches("gpt-5", "gpt-5-2026-01")[0] is True
    assert model_matches("claude-sonnet-4-5", "claude-sonnet-4-5-20250929")[0] is True
    assert model_matches("gemini-2.5-pro", "gemini-2.5-pro-preview-03-25")[0] is True
    assert model_matches("gpt-5", "gpt-5-mini")[0] is False
    assert model_matches("gpt-5", "deepseek-chat")[0] is False
    assert model_matches("claude-sonnet-4-5", "claude-haiku-4-5")[0] is False


def test_coding_bwrap_sandbox_blocks_home_and_network():
    if not _bwrap_available():
        return
    home_dir = os.path.expanduser("~")
    candidate = f"""
import os, socket
def probe():
    tg = os.path.exists({os.path.join(home_dir, ".local/share/TelegramDesktop")!r})
    ssh = os.path.exists({os.path.join(home_dir, ".ssh")!r})
    net_ok = False
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.5)
        s.connect(("1.1.1.1", 80))
        net_ok = True
    except OSError:
        net_ok = False
    return tg, ssh, net_ok
"""
    test_code = """
from candidate import probe
def test_sandbox_enforced():
    tg, ssh, net_ok = probe()
    assert tg is False
    assert ssh is False
    assert net_ok is False
"""
    passed, out, mode = _run_isolated_pytest(candidate, test_code)
    assert "bubblewrap" in mode
    assert passed is True, out


def test_seatbelt_profile_generation():
    profile = _build_seatbelt_profile("/tmp/work_dir", home_dir="/Users/alice")
    assert "(deny network*)" in profile
    assert '(deny file-read-data file-read-xattr file-write* (subpath "/Users/alice"))' in profile
    assert "(allow file-read-metadata)" in profile
    assert "(allow file-read* file-write*" in profile


def test_windows_clean_env_isolation():
    fake_win_env = {
        "PATH": r"C:\Windows\System32",
        "SYSTEMROOT": r"C:\Windows",
        "COMSPEC": r"C:\Windows\System32\cmd.exe",
        "USERPROFILE": r"C:\Users\Alice",
        "APPDATA": r"C:\Users\Alice\AppData\Roaming",
        "LOCALAPPDATA": r"C:\Users\Alice\AppData\Local",
        "LLM_AUDIT_API_KEY": "sk-secret",
        "OPENAI_API_KEY": "sk-secret2",
    }
    cleaned = _build_clean_env(r"C:\Temp\work_dir", platform="win32", base_env=fake_win_env)
    assert cleaned["USERPROFILE"] == r"C:\Temp\work_dir"
    assert cleaned["APPDATA"] == r"C:\Temp\work_dir"
    assert cleaned["LOCALAPPDATA"] == r"C:\Temp\work_dir"
    assert cleaned["TEMP"] == r"C:\Temp\work_dir"
    assert cleaned["TMP"] == r"C:\Temp\work_dir"
    assert cleaned["SYSTEMROOT"] == r"C:\Windows"
    assert cleaned["COMSPEC"] == r"C:\Windows\System32\cmd.exe"
    assert ";" in cleaned["PATH"]
    assert "Scripts" in cleaned["PATH"]
    assert "LLM_AUDIT_API_KEY" not in cleaned
    assert "OPENAI_API_KEY" not in cleaned
