from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from scripts.models import (
    AuditRequest,
    ChatMessage,
    SuiteResult,
    TestCaseResult,
)
from scripts.suites.base import BaseSuite, SuiteContext, detect_cjk, extract_python_code

CODING_TASKS: list[dict[str, str]] = [
    {
        "id": "weighted_interval_schedule",
        "prompt": (
            "Write pure Python 3.11+ code (no external packages) implementing:\n"
            "`def max_non_overlapping_weight(intervals: list[tuple[int, int, int]]) -> tuple[int, list[int]]:`\n\n"
            "Rules:\n"
            "- Each element is `(start, end, weight)` representing half-open interval `[start, end)` with `start < end` and `weight >= 0`.\n"
            "- Touching intervals `[a, b)` and `[b, c)` do NOT overlap.\n"
            "- Return `(max_weight, sorted_original_indices)` choosing a non-overlapping subset maximizing total weight.\n"
            "- If multiple subsets achieve the same maximum weight, return the lexicographically smallest sorted list of original indices.\n"
            "- Ignore any interval with `weight <= 0` or `start >= end`.\n"
            "Return ONLY the Python code in a ```python block."
        ),
        "test_code": '''
import pytest
from candidate import max_non_overlapping_weight

def test_empty_and_invalid():
    assert max_non_overlapping_weight([]) == (0, [])
    assert max_non_overlapping_weight([(2, 2, 10), (5, 1, 9), (0, 3, 0)]) == (0, [])

def test_touching_and_negative_coords():
    intervals = [(-10, -5, 4), (-5, 0, 6), (-10, 0, 9)]
    assert max_non_overlapping_weight(intervals) == (10, [0, 1])

def test_lex_tiebreak():
    # Subset [0] gives weight 10; subset [1, 2] gives weight 10 -> [0] < [1, 2]
    intervals = [(0, 4, 10), (0, 2, 5), (2, 4, 5)]
    assert max_non_overlapping_weight(intervals) == (10, [0])

def test_lex_tiebreak_reversed_order():
    # Subset [0, 1] gives 10; subset [2] gives 10 -> [0, 1] < [2]
    intervals = [(0, 2, 5), (2, 4, 5), (0, 4, 10)]
    assert max_non_overlapping_weight(intervals) == (10, [0, 1])

def test_complex_dp():
    intervals = [(1, 3, 5), (2, 5, 6), (4, 6, 5), (6, 7, 4), (5, 8, 11), (7, 9, 2)]
    w, idxs = max_non_overlapping_weight(intervals)
    assert w == 17
    # Validate non-overlapping
    chosen = sorted(intervals[i] for i in idxs)
    for a, b in zip(chosen, chosen[1:]):
        assert a[1] <= b[0]
    assert sum(intervals[i][2] for i in idxs) == 17
''',
    },
    {
        "id": "csv_state_lexer",
        "prompt": (
            "Write pure Python 3.11+ code implementing an RFC-4180 CSV parser from scratch WITHOUT importing `csv`:\n"
            "`def parse_csv_records(text: str, delimiter: str = \",\") -> list[list[str]]:`\n\n"
            "Rules:\n"
            "- Validate `len(delimiter) == 1` and `delimiter not in ('\"', '\\n', '\\r')`, else raise `ValueError`.\n"
            "- Support quoted fields with doubled quotes (`\"\"` -> `\"`), embedded newlines (`\\n`, `\\r\\n`), and delimiters inside quotes.\n"
            "- Trailing delimiter produces a trailing empty cell (`\"a,b,\"` -> `[[\"a\", \"b\", \"\"]]`).\n"
            "- Support both `\\r\\n` and `\\n` row separators outside quotes.\n"
            "- Empty string `\"\"` returns `[]`. A single trailing newline at the very end of `text` terminates the final row without adding an extra empty record; an explicit internal blank line produces `[\"\"]`.\n"
            "- Raise `ValueError` on unclosed quote or non-delimiter/non-newline character immediately after a closing quote.\n"
            "Return ONLY the Python code in a ```python block."
        ),
        "test_code": '''
import ast
import pathlib
import pytest
from candidate import parse_csv_records

def test_no_stdlib_csv_import():
    src = pathlib.Path("candidate.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "csv" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "csv"

def test_empty_and_simple():
    assert parse_csv_records("") == []
    assert parse_csv_records("a,b,c\\n1,2,3\\n") == [["a", "b", "c"], ["1", "2", "3"]]
    assert parse_csv_records("a,b,\\r\\n1,,3") == [["a", "b", ""], ["1", "", "3"]]

def test_quotes_multiline_escaped():
    raw = 'id,note,val\\n1,"hello, ""world""\\nline2",42\\n2,"",0\\n'
    assert parse_csv_records(raw) == [
        ["id", "note", "val"],
        ["1", 'hello, "world"\\nline2', "42"],
        ["2", "", "0"],
    ]

def test_internal_blank_line_and_custom_delim():
    assert parse_csv_records("a;b\\n\\nc;d", delimiter=";") == [["a", "b"], [""], ["c", "d"]]

def test_malformed_raises():
    with pytest.raises(ValueError):
        parse_csv_records('a,"unclosed')
    with pytest.raises(ValueError):
        parse_csv_records('"ok"bad,2')
''',
    },
    {
        "id": "thread_safe_ttl_lru",
        "prompt": (
            "Write pure Python 3.11+ code implementing a thread-safe bounded LRU+TTL cache:\n"
            "```python\n"
            "class TTLLRUCache:\n"
            "    def __init__(self, capacity: int, clock=None) -> None: ...\n"
            "    def get(self, key: str):\n"
            "    def put(self, key: str, value, ttl_seconds: float | None = None) -> None: ...\n"
            "    def size(self) -> int: ...\n"
            "```\n"
            "Rules:\n"
            "- Raise `ValueError` if `capacity < 1`.\n"
            "- `clock` defaults to `time.monotonic` when `None`.\n"
            "- Protect all operations with `threading.RLock`.\n"
            "- An item with `ttl_seconds is not None` expires when `clock() >= expires_at` (for `ttl_seconds <= 0`, expires immediately).\n"
            "- `get(key)` returns `None` if missing or expired (and deletes expired entry); otherwise marks key most-recently-used and returns value.\n"
            "- `put(key, value, ttl_seconds=None)` updates existing key (refreshing recency and TTL) or inserts new key; before LRU eviction at full capacity, purge any expired entries first, then evict LRU if still full.\n"
            "- `size()` purges expired entries or counts only non-expired items.\n"
            "Return ONLY the Python code in a ```python block."
        ),
        "test_code": '''
from concurrent.futures import ThreadPoolExecutor
import pytest
from candidate import TTLLRUCache

class FakeClock:
    def __init__(self):
        self.t = 100.0
    def __call__(self):
        return self.t
    def advance(self, dt):
        self.t += dt

def test_invalid_capacity():
    with pytest.raises(ValueError):
        TTLLRUCache(0)

def test_ttl_purge_before_lru_eviction():
    clk = FakeClock()
    c = TTLLRUCache(2, clock=clk)
    c.put("a", 1, ttl_seconds=5.0)
    c.put("b", 2, ttl_seconds=20.0)
    clk.advance(6.0)
    # "a" is expired; inserting "c" should purge "a" without evicting "b"
    c.put("c", 3, ttl_seconds=20.0)
    assert c.get("a") is None
    assert c.get("b") == 2
    assert c.get("c") == 3
    assert c.size() == 2

def test_lru_order_and_update():
    clk = FakeClock()
    c = TTLLRUCache(2, clock=clk)
    c.put("k1", "v1")
    c.put("k2", "v2")
    assert c.get("k1") == "v1"
    c.put("k3", "v3")
    assert c.get("k2") is None
    assert c.get("k1") == "v1"
    c.put("k1", "v1_new", ttl_seconds=2.0)
    clk.advance(2.0)
    assert c.get("k1") is None

def test_concurrent_stress():
    c = TTLLRUCache(16)
    def worker(wid):
        for i in range(60):
            k = f"k_{(wid * 7 + i) % 25}"
            c.put(k, i, ttl_seconds=0.05 if i % 5 == 0 else None)
            c.get(k)
            assert c.size() <= 16
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(worker, range(8)))
''',
    },
    {
        "id": "safe_sandbox_path",
        "prompt": (
            "Write pure Python 3.11+ code implementing a logical POSIX sandbox path resolver (do NOT touch the real filesystem):\n"
            "`def resolve_sandbox_path(root: str, user_path: str) -> str:`\n\n"
            "Rules:\n"
            "- `root` must be a non-empty POSIX path; normalize `root` logically (e.g. `posixpath.normpath`).\n"
            "- Reject empty `user_path`, whitespace-only `user_path`, leading `/`, null bytes (`\\x00`), backslashes (`\\\\`), or URL-encoded traversal sequences (`%2e`, `%2f`, `%5c`, case-insensitive) by raising `ValueError`.\n"
            "- Resolve `.` and `..` segments inside `user_path` purely logically relative to `root`.\n"
            "- Reject any path that escapes `root` (including sibling prefix collisions like `root='/var/app'` resolving to `'/var/app_secret/x'` or resolving to parent `/var`) by raising `ValueError`.\n"
            "- Allow resolving to a file or subdirectory strictly inside `root` (or `root` itself if e.g. `user_path='.'`).\n"
            "Return ONLY the Python code in a ```python block."
        ),
        "test_code": '''
import pytest
from candidate import resolve_sandbox_path

def test_valid_paths():
    assert resolve_sandbox_path("/var/app", "logs/2026/out.txt") == "/var/app/logs/2026/out.txt"
    assert resolve_sandbox_path("/var/app/", "./a/../b/c.py") == "/var/app/b/c.py"
    assert resolve_sandbox_path("/var/app", ".") == "/var/app"

def test_reject_escapes_and_prefix_collision():
    for bad in [
        "",
        "/etc/passwd",
        "../etc/passwd",
        "a/../../etc/passwd",
        "../app_secret/token",
        "dir/../../app_secret",
        "file.txt\\x00.png",
        "sub\\\\secret",
        "%2e%2e/secret",
        "a/%2E%2E/%2fsecret",
    ]:
        with pytest.raises(ValueError):
            resolve_sandbox_path("/var/app", bad)
''',
    },
    {
        "id": "topo_scheduler_cycle",
        "prompt": (
            "Write pure Python 3.11+ code implementing:\n"
            "`def schedule_tasks(tasks: list[str], dependencies: list[tuple[str, str]]) -> tuple[bool, list[str]]:`\n\n"
            "Rules:\n"
            "- Each tuple `(u, v)` in `dependencies` means task `u` must execute BEFORE task `v`.\n"
            "- Raise `ValueError` if `tasks` contains duplicates or if any `u`/`v` in `dependencies` is not in `tasks`.\n"
            "- Ignore duplicate edges in `dependencies`.\n"
            "- If the graph is acyclic, return `(True, order)` where `order` is the lexicographically smallest valid topological ordering.\n"
            "- If the graph contains a cycle, return `(False, cycle)` where `cycle` is a directed cycle `[c0, c1, ..., c0]` with `len(cycle) >= 2`, `cycle[0] == cycle[-1]`, and every `(cycle[i], cycle[i+1])` present in `dependencies`.\n"
            "Return ONLY the Python code in a ```python block."
        ),
        "test_code": '''
import pytest
from candidate import schedule_tasks

def test_lexicographical_topo():
    tasks = ["d", "b", "a", "c"]
    deps = [("b", "d"), ("a", "d")]
    ok, res = schedule_tasks(tasks, deps)
    assert ok is True
    assert res == ["a", "b", "c", "d"]

def test_diamond_and_duplicates():
    ok, res = schedule_tasks(["c", "b", "a"], [("c", "a"), ("c", "a"), ("b", "a")])
    assert ok is True
    assert res == ["b", "c", "a"]

def test_self_loop():
    ok, cyc = schedule_tasks(["a", "b"], [("a", "a")])
    assert ok is False
    assert cyc == ["a", "a"]

def test_cycle_inside_dag():
    deps = [("init", "x"), ("x", "y"), ("y", "z"), ("z", "x"), ("z", "done")]
    ok, cyc = schedule_tasks(["init", "x", "y", "z", "done"], deps)
    assert ok is False
    assert len(cyc) >= 2 and cyc[0] == cyc[-1]
    edge_set = set(deps)
    for u, v in zip(cyc, cyc[1:]):
        assert (u, v) in edge_set

def test_validation_errors():
    with pytest.raises(ValueError):
        schedule_tasks(["a", "a"], [])
    with pytest.raises(ValueError):
        schedule_tasks(["a"], [("a", "missing")])
''',
    },
    {
        "id": "semver_matcher",
        "prompt": (
            "Write pure Python 3.11+ code implementing a SemVer 2.0.0 constraint evaluator:\n"
            "`def matches_semver_constraint(version: str, constraint: str) -> bool:`\n\n"
            "Rules:\n"
            "- Parse strict SemVer 2.0.0 `MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]` (no leading zeros on numeric MAJOR/MINOR/PATCH or numeric prerelease identifiers); raise `ValueError` on invalid `version` or invalid `constraint`.\n"
            "- Build metadata `+...` is ignored for precedence.\n"
            "- Pre-release precedence follows SemVer 2.0.0: pre-release < release; dot-separated identifiers compared left-to-right (numeric < alphanumeric; numeric compared as integers).\n"
            "- Constraints can be space- or comma-separated AND clauses (e.g. `'>=1.2.0, <2.0.0'` or `'>=1.0.0 !=1.2.0'`).\n"
            "- Support operators: `=`, `==`, `!=`, `>`, `>=`, `<`, `<=`, `~` (`~1.2.3` -> `>=1.2.3 <1.3.0`), `^` (`^1.2.3` -> `>=1.2.3 <2.0.0`, `^0.2.3` -> `>=0.2.3 <0.3.0`, `^0.0.3` -> `>=0.0.3 <0.0.4`). Bare version `1.2.3` equals `=1.2.3`.\n"
            "- Pre-release isolation: if `version` has a pre-release tag, it ONLY satisfies the constraint if at least one comparator in the constraint explicitly specifies a pre-release tag with the exact same `(major, minor, patch)` tuple (note: `!=` comparators do not opt-in to pre-releases).\n"
            "Return ONLY the Python code in a ```python block."
        ),
        "test_code": '''
import pytest
from candidate import matches_semver_constraint

def test_basic_and_build():
    assert matches_semver_constraint("1.2.3+build.45", "=1.2.3") is True
    assert matches_semver_constraint("1.5.0", ">=1.2.0, <2.0.0 !=1.4.0") is True
    assert matches_semver_constraint("1.4.0", ">=1.2.0 !=1.4.0") is False

def test_caret_and_tilde():
    assert matches_semver_constraint("1.9.9", "^1.2.3") is True
    assert matches_semver_constraint("2.0.0", "^1.2.3") is False
    assert matches_semver_constraint("0.2.9", "^0.2.3") is True
    assert matches_semver_constraint("0.3.0", "^0.2.3") is False
    assert matches_semver_constraint("0.0.3", "^0.0.3") is True
    assert matches_semver_constraint("0.0.4", "^0.0.3") is False
    assert matches_semver_constraint("1.2.9", "~1.2.3") is True
    assert matches_semver_constraint("1.3.0", "~1.2.3") is False

def test_prerelease_precedence_and_isolation():
    assert matches_semver_constraint("2.0.0-alpha.1", "^1.2.3") is False
    assert matches_semver_constraint("2.0.0-alpha.1", ">=1.0.0 <2.0.0") is False
    assert matches_semver_constraint("1.0.0-10", ">1.0.0-2 <=1.0.0-alpha") is True
    assert matches_semver_constraint("1.2.3-beta.2", ">=1.2.3-beta.1 <2.0.0") is True

def test_invalid_inputs():
    with pytest.raises(ValueError):
        matches_semver_constraint("01.2.3", "^1.0.0")
    with pytest.raises(ValueError):
        matches_semver_constraint("1.2", "^1.0.0")
    with pytest.raises(ValueError):
        matches_semver_constraint("1.2.3", "invalid_op_1.0")
''',
    },
]


def _build_bwrap_prefix(work_dir: str) -> list[str]:
    """Construct a bubblewrap command isolating filesystem, home dir, IPC/PID, and network."""
    cmd = [
        "bwrap",
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
        "--ro-bind", "/usr", "/usr",
    ]
    for link in ("/bin", "/lib", "/lib64"):
        if os.path.islink(link):
            cmd.extend(["--symlink", os.readlink(link), link])
        elif os.path.isdir(link):
            cmd.extend(["--ro-bind", link, link])

    home_dir = os.path.expanduser("~")
    cmd.extend(["--tmpfs", "/tmp"])
    if home_dir and home_dir.startswith("/"):
        cmd.extend(["--tmpfs", home_dir])

    base_real = os.path.realpath(sys.base_prefix)
    prefix_abs = os.path.abspath(sys.prefix)
    for p in dict.fromkeys([base_real, prefix_abs]):
        if p and not p.startswith("/usr/") and p != "/usr" and os.path.exists(p):
            cmd.extend(["--ro-bind", p, p])

    if os.path.islink(sys.executable):
        raw_target = os.readlink(sys.executable)
        abs_target = os.path.normpath(os.path.join(os.path.dirname(sys.executable), raw_target))
        cur = abs_target
        while cur and cur != "/" and cur != home_dir:
            if os.path.islink(cur):
                cmd.extend(["--symlink", os.readlink(cur), cur])
            cur = os.path.dirname(cur)

    cmd.extend([
        "--dev", "/dev",
        "--proc", "/proc",
        "--bind", work_dir, "/work",
        "--chdir", "/work",
        "--clearenv",
        "--setenv", "PATH", f"{prefix_abs}/bin:/usr/bin:/bin",
        "--setenv", "HOME", "/work",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
    ])
    return cmd


@functools.lru_cache(maxsize=1)
def _bwrap_available() -> bool:
    if not sys.platform.startswith("linux") or shutil.which("bwrap") is None:
        return False
    try:
        with tempfile.TemporaryDirectory(prefix="llm_audit_bwrap_probe_") as tmpdir:
            cmd = _build_bwrap_prefix(tmpdir) + [sys.executable, "-c", "import pytest"]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5.0)
            return proc.returncode == 0
    except Exception:
        return False


def _sb_escape(path: str) -> str:
    return path.replace("\\", "\\\\").replace('"', '\\"')


def _build_seatbelt_profile(work_dir: str, home_dir: str | None = None) -> str:
    """Build a macOS sandbox-exec (Seatbelt) profile blocking network and user home reads/writes."""
    work_real = os.path.realpath(work_dir)
    home_raw = home_dir if home_dir is not None else os.path.expanduser("~")
    home_real = os.path.realpath(home_raw) if home_raw else ""

    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(allow file-read-metadata)",
    ]
    if home_real and home_real.startswith("/") and home_real != "/":
        lines.append(f'(deny file-read-data file-read-xattr file-write* (subpath "{_sb_escape(home_real)}"))')

    allowed_read_roots: list[str] = []
    for cand in (
        os.path.abspath(sys.prefix),
        os.path.realpath(sys.prefix),
        os.path.abspath(sys.base_prefix),
        os.path.realpath(sys.base_prefix),
    ):
        if cand and cand.startswith("/") and cand not in allowed_read_roots:
            allowed_read_roots.append(cand)

    if os.path.islink(sys.executable):
        raw_target = os.readlink(sys.executable)
        abs_target = os.path.normpath(os.path.join(os.path.dirname(sys.executable), raw_target))
        target_parent = os.path.dirname(os.path.dirname(abs_target))
        if target_parent and target_parent.startswith("/") and target_parent not in allowed_read_roots:
            allowed_read_roots.append(target_parent)

    for root in allowed_read_roots:
        lines.append(f'(allow file-read-data (subpath "{_sb_escape(root)}"))')

    lines.append(f'(allow file-read* file-write* (subpath "{_sb_escape(work_real)}"))')
    return "\n".join(lines) + "\n"


@functools.lru_cache(maxsize=1)
def _seatbelt_available() -> bool:
    if sys.platform != "darwin" or shutil.which("sandbox-exec") is None:
        return False
    try:
        with tempfile.TemporaryDirectory(prefix="llm_audit_sb_probe_") as tmpdir:
            profile = _build_seatbelt_profile(tmpdir)
            proc = subprocess.run(
                ["sandbox-exec", "-p", profile, sys.executable, "-c", "import pytest"],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            return proc.returncode == 0
    except Exception:
        return False


def _build_clean_env(
    tmpdir: str,
    platform: str | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a minimal subprocess environment hiding API keys and user profile directories."""
    plat = platform or sys.platform
    src_env = os.environ if base_env is None else base_env
    if plat == "win32":
        scripts_dir = os.path.join(os.path.abspath(sys.prefix), "Scripts")
        path_val = f"{scripts_dir};{src_env.get('PATH', '')}"
        env: dict[str, str] = {
            "PATH": path_val,
            "HOME": tmpdir,
            "USERPROFILE": tmpdir,
            "APPDATA": tmpdir,
            "LOCALAPPDATA": tmpdir,
            "TEMP": tmpdir,
            "TMP": tmpdir,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1",
        }
        for safe_key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"):
            if safe_key in src_env:
                env[safe_key] = src_env[safe_key]
        return env

    bin_dir = os.path.join(os.path.abspath(sys.prefix), "bin")
    return {
        "PATH": f"{bin_dir}:{src_env.get('PATH', '/usr/local/bin:/usr/bin:/bin')}",
        "HOME": tmpdir,
        "TMPDIR": tmpdir,
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _run_windows_job_subprocess(
    cmd: list[str],
    cwd: str,
    env: dict[str, str],
    timeout: float,
) -> tuple[bool, str, str]:
    """Run subprocess on Windows constrained by a Job Object (process limit + kill on close)."""
    import ctypes
    from ctypes import wintypes

    sandbox_label = "windows_job (redirected USERPROFILE/APPDATA)"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    job_handle = None
    proc: subprocess.Popen[str] | None = None
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        job_handle = kernel32.CreateJobObjectW(None, None)
        if job_handle:
            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (0x2000) | JOB_OBJECT_LIMIT_ACTIVE_PROCESS (0x0008)
            info.BasicLimitInformation.LimitFlags = 0x2000 | 0x0008
            info.BasicLimitInformation.ActiveProcessLimit = 16
            # JobObjectExtendedLimitInformation = 9
            kernel32.SetInformationJobObject(job_handle, 9, ctypes.byref(info), ctypes.sizeof(info))

        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        if job_handle:
            kernel32.AssignProcessToJobObject(job_handle, int(proc._handle))  # type: ignore[attr-defined]
        stdout, stderr = proc.communicate(timeout=timeout)
        out = ((stdout or "") + "\n" + (stderr or "")).strip()
        return proc.returncode == 0, out[-800:], sandbox_label
    except subprocess.TimeoutExpired:
        if proc is not None:
            proc.kill()
            proc.communicate()
        return False, f"Execution timed out after {timeout}s", sandbox_label
    except Exception:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.communicate()
        # Fallback cleanly if JobObject API unavailable
        proc2 = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=creationflags,
        )
        out2 = (proc2.stdout + "\n" + proc2.stderr).strip()
        return proc2.returncode == 0, out2[-800:], "subprocess_env_only (win32)"
    finally:
        if job_handle:
            try:
                ctypes.windll.kernel32.CloseHandle(job_handle)  # type: ignore[attr-defined]
            except Exception:
                pass


def _run_isolated_pytest(candidate_code: str, test_code: str, timeout: float = 12.0) -> tuple[bool, str, str]:
    with tempfile.TemporaryDirectory(prefix="llm_audit_code_") as tmpdir:
        tmp_path = Path(tmpdir)
        (tmp_path / "candidate.py").write_text(candidate_code, encoding="utf-8")
        (tmp_path / "test_candidate.py").write_text(test_code, encoding="utf-8")

        clean_env = _build_clean_env(tmpdir)

        if _bwrap_available():
            cmd = _build_bwrap_prefix(tmpdir) + [sys.executable, "-m", "pytest", "-q", "--tb=short"]
            sandbox_mode = "bubblewrap (--unshare-all/--unshare-net)"
            run_kwargs: dict[str, Any] = {
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": timeout,
            }
        elif _seatbelt_available():
            profile = _build_seatbelt_profile(tmpdir)
            cmd = ["sandbox-exec", "-p", profile, sys.executable, "-m", "pytest", "-q", "--tb=short"]
            sandbox_mode = "sandbox-exec (macOS Seatbelt, no-net/no-home)"
            run_kwargs = {
                "cwd": tmpdir,
                "env": clean_env,
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": timeout,
            }
        elif sys.platform == "win32":
            cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short"]
            try:
                return _run_windows_job_subprocess(cmd, tmpdir, clean_env, timeout)
            except subprocess.TimeoutExpired:
                return False, f"Execution timed out after {timeout}s", "subprocess_env_only (win32)"
            except Exception as exc:
                return False, f"Subprocess execution failed: {exc}", "subprocess_env_only (win32)"
        else:
            cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short"]
            sandbox_mode = "subprocess_env_only"
            run_kwargs = {
                "cwd": tmpdir,
                "env": clean_env,
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": timeout,
            }

        try:
            proc = subprocess.run(cmd, **run_kwargs)
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return proc.returncode == 0, out[-800:], sandbox_mode
        except subprocess.TimeoutExpired:
            return False, f"Execution timed out after {timeout}s", sandbox_mode
        except Exception as exc:
            return False, f"Subprocess execution failed: {exc}", sandbox_mode


class CodingSuite(BaseSuite):
    name = "coding"

    async def run(self, ctx: SuiteContext) -> SuiteResult:
        tests: list[TestCaseResult] = []
        for task in CODING_TASKS:
            resp = await ctx.call(
                AuditRequest(
                    messages=[ChatMessage(role="user", content=task["prompt"])],
                    max_tokens=2400,
                    temperature=0.0,
                    test_id=f"coding_{task['id']}",
                )
            )
            if resp.error:
                tests.append(
                    TestCaseResult(
                        name=task["id"],
                        status="error",
                        score=0.0,
                        summary=f"API error: {resp.error[:140]}",
                    )
                )
                continue

            code = extract_python_code(resp.text)
            cjk = detect_cjk(resp.text + "\n" + resp.reasoning_text)
            passed, pytest_out, sandbox_mode = _run_isolated_pytest(code, task["test_code"])

            tests.append(
                TestCaseResult(
                    name=task["id"],
                    status="pass" if passed else "fail",
                    score=1.0 if passed else 0.0,
                    summary=(
                        f"pytest PASS [{sandbox_mode}] ({resp.usage.output_tokens} tok)"
                        if passed
                        else f"pytest FAIL [{sandbox_mode}]: {pytest_out.splitlines()[-1] if pytest_out else 'unknown'}"
                    ),
                    details={
                        "sandbox": sandbox_mode,
                        "pytest_output": pytest_out,
                        "cjk_leaks": cjk[:5],
                        "output_tokens": resp.usage.output_tokens,
                    },
                )
            )

        return self.aggregate_suite(self.name, tests)
