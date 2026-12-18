#!/usr/bin/env python3
"""Drop-in RLVR code-grading reward bridge for veRL / vime / slime backed by Mantyq /dev/kvm microVM."""
from __future__ import annotations

import atexit
import ctypes
import queue
import re
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

MANTYQ_OK = 0
MANTYQ_SANDBOX_TIMEOUT = -6
MANTYQ_SANDBOX_FAULT = -7
MANTYQ_SANDBOX_VIOLATION = -8
MANTYQ_SANDBOX_FLAG_MICROVM = 1 << 2
MANTYQ_MJOB_MAGIC = 0x424F4A4D
MANTYQ_MAX_PAYLOAD = 65536
MANTYQ_MAX_OUT = 65536

_REPO_ROOT = Path(__file__).resolve().parent.parent


class MantyqSandboxResult(ctypes.Structure):
    """Exact ABI mirror of mantyq_sandbox_result_t in include/mantyq.h."""

    _fields_ = [
        ("status", ctypes.c_int32),
        ("exit_code", ctypes.c_int32),
        ("out_len", ctypes.c_uint32),
        ("dirty_pages", ctypes.c_uint32),
        ("exec_ns", ctypes.c_uint64),
        ("reset_ns", ctypes.c_uint64),
        ("ram_hash", ctypes.c_uint64),
    ]


@dataclass
class SandboxOutcome:
    status: int
    exit_code: int
    output: str
    dirty_pages: int
    exec_ms: float
    reset_ms: float

    @property
    def passed(self) -> bool:
        return self.status == MANTYQ_OK and self.exit_code == 0


def pack_mjob(cmd: str, files: Optional[Mapping[str, Union[str, bytes]]] = None) -> bytes:
    """Encode a command + multi-file workspace packet for the microVM /init flat MMIO ring."""
    cmd_b = cmd.encode("utf-8")
    items = list(files.items()) if files else []
    parts = [struct.pack("<IIII", MANTYQ_MJOB_MAGIC, len(cmd_b), len(items), 0), cmd_b]
    for rel_path, content in items:
        pb = rel_path.encode("utf-8")
        db = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        parts.append(struct.pack("<HI", len(pb), len(db)))
        parts.append(pb)
        parts.append(db)
    blob = b"".join(parts)
    if len(blob) > MANTYQ_MAX_PAYLOAD:
        raise ValueError(f"MJOB payload {len(blob)} B exceeds MANTYQ_MAX_PAYLOAD ({MANTYQ_MAX_PAYLOAD})")
    return blob


def extract_code_block(text: str, lang_hints: Sequence[str] = ("python", "py", "c", "c11")) -> str:
    """Extract fenced markdown code block if present; otherwise return raw text."""
    for lang in lang_hints:
        m = re.search(rf"```{re.escape(lang)}\s*\n(.*?)```", text, flags=re.S | re.I)
        if m:
            return m.group(1)
    m = re.search(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", text, flags=re.S)
    return m.group(1) if m else text


def _load_tcb_lib(lib_path: Optional[str] = None) -> ctypes.CDLL:
    if lib_path:
        lib = ctypes.CDLL(lib_path)
    else:
        for cand in (
            _REPO_ROOT / "build" / "libmantyq_tcb.so",
            _REPO_ROOT / "build" / "libmantyq.so",
            _REPO_ROOT / "build" / "libmantyq_rocm.so",
        ):
            if cand.exists():
                lib = ctypes.CDLL(str(cand))
                break
        else:
            raise FileNotFoundError("No built libmantyq_tcb.so or libmantyq.so found in build/")
    lib.mantyq_sandbox_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.mantyq_sandbox_open.restype = ctypes.c_int
    lib.mantyq_sandbox_exec.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(MantyqSandboxResult),
    ]
    lib.mantyq_sandbox_exec.restype = ctypes.c_int
    lib.mantyq_sandbox_close.argtypes = [ctypes.c_void_p]
    lib.mantyq_sandbox_close.restype = None
    return lib


class MantyqCodeVerifier:
    """Thread-safe pool of pre-booted /dev/kvm Linux microVM snapshot workers."""

    def __init__(
        self,
        vmm_bin: Optional[str] = None,
        microvm_dir: Optional[str] = None,
        lib_path: Optional[str] = None,
        pool_size: int = 1,
        default_timeout_ms: int = 5000,
    ) -> None:
        self.lib = _load_tcb_lib(lib_path)
        self.vmm_bin = str(vmm_bin or (_REPO_ROOT / "build" / "mantyq-vmm"))
        self.microvm_dir = str(microvm_dir or (_REPO_ROOT / "build" / "microvm"))
        self.default_timeout_ms = int(default_timeout_ms)
        self._handles: List[ctypes.c_void_p] = []
        self._pool: queue.Queue[ctypes.c_void_p] = queue.Queue()
        self._closed = False
        self._lock = threading.Lock()

        for _ in range(max(1, int(pool_size))):
            h = ctypes.c_void_p(0)
            rc = self.lib.mantyq_sandbox_open(
                self.vmm_bin.encode("utf-8"),
                self.microvm_dir.encode("utf-8"),
                ctypes.byref(h),
            )
            if rc != MANTYQ_OK or not h.value:
                self.close()
                raise RuntimeError(f"mantyq_sandbox_open failed (rc={rc}) for {self.vmm_bin} {self.microvm_dir}")
            self._handles.append(h)
            self._pool.put(h)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for h in self._handles:
                if h.value:
                    self.lib.mantyq_sandbox_close(h)
            self._handles.clear()

    def __enter__(self) -> "MantyqCodeVerifier":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def run_job(
        self,
        cmd: str,
        files: Optional[Mapping[str, Union[str, bytes]]] = None,
        timeout_ms: Optional[int] = None,
    ) -> SandboxOutcome:
        payload = pack_mjob(cmd, files) if files is not None else cmd.encode("utf-8")
        tmo = int(timeout_ms if timeout_ms is not None else self.default_timeout_ms)
        out_buf = ctypes.create_string_buffer(MANTYQ_MAX_OUT)
        res = MantyqSandboxResult()
        h = self._pool.get()
        try:
            rc = self.lib.mantyq_sandbox_exec(
                h, payload, len(payload), tmo, MANTYQ_SANDBOX_FLAG_MICROVM,
                out_buf, MANTYQ_MAX_OUT, ctypes.byref(res),
            )
        finally:
            self._pool.put(h)
        status = int(res.status if res.status != 0 else rc)
        text = out_buf.raw[: min(res.out_len, MANTYQ_MAX_OUT)].decode("utf-8", errors="replace")
        return SandboxOutcome(
            status=status,
            exit_code=int(res.exit_code),
            output=text,
            dirty_pages=int(res.dirty_pages),
            exec_ms=res.exec_ns / 1e6,
            reset_ms=res.reset_ns / 1e6,
        )

    def verify_python_pytest(
        self,
        solution_code: str,
        test_code: str,
        extra_files: Optional[Mapping[str, Union[str, bytes]]] = None,
        timeout_ms: Optional[int] = None,
    ) -> Tuple[float, SandboxOutcome]:
        files: Dict[str, Union[str, bytes]] = dict(extra_files or {})
        files["solution.py"] = solution_code
        files["test_solution.py"] = test_code
        outcome = self.run_job("python3 -m pytest -q --disable-warnings --tb=short test_solution.py", files, timeout_ms)
        return (1.0 if outcome.passed else 0.0), outcome

    def verify_c_gcc(
        self,
        solution_code: str,
        test_code: str,
        extra_files: Optional[Mapping[str, Union[str, bytes]]] = None,
        timeout_ms: Optional[int] = None,
    ) -> Tuple[float, SandboxOutcome]:
        files: Dict[str, Union[str, bytes]] = dict(extra_files or {})
        files["solution.c"] = solution_code
        files["test_main.c"] = test_code
        cmd = "gcc -std=c11 -O2 -Wall -Wextra -Werror solution.c test_main.c -lm -o run_test && ./run_test"
        outcome = self.run_job(cmd, files, timeout_ms)
        return (1.0 if outcome.passed else 0.0), outcome

    def verify_batch(
        self, jobs: Sequence[Tuple[str, Optional[Mapping[str, Union[str, bytes]]], int]]
    ) -> List[SandboxOutcome]:
        if len(self._handles) <= 1 or len(jobs) <= 1:
            return [self.run_job(c, f, t) for c, f, t in jobs]
        with ThreadPoolExecutor(max_workers=len(self._handles)) as ex:
            return list(ex.map(lambda j: self.run_job(j[0], j[1], j[2]), jobs))


_GLOBAL_LOCK = threading.Lock()
_GLOBAL_VERIFIER: Optional[MantyqCodeVerifier] = None


def _get_default_verifier() -> MantyqCodeVerifier:
    global _GLOBAL_VERIFIER
    with _GLOBAL_LOCK:
        if _GLOBAL_VERIFIER is None:
            _GLOBAL_VERIFIER = MantyqCodeVerifier(pool_size=1)
            atexit.register(_GLOBAL_VERIFIER.close)
        return _GLOBAL_VERIFIER


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[Dict[str, Any]] = None,
) -> float:
    """veRL / vime / slime compatible reward hook returning 1.0 on full pass, 0.0 otherwise."""
    info = extra_info or {}
    verifier: MantyqCodeVerifier = info.get("verifier") or _get_default_verifier()
    timeout_ms = int(info.get("timeout_ms", 5000))
    lang = str(info.get("language", "")).lower()
    if not lang:
        ds = (data_source or "").lower()
        lang = "c" if any(k in ds for k in ("c11", "gcc", "clang", "_c")) else "python"

    code = extract_code_block(solution_str, ("c", "c11") if lang == "c" else ("python", "py"))
    if isinstance(ground_truth, dict):
        test_code = str(ground_truth.get("test_code", ""))
        extra_files = ground_truth.get("files")
        timeout_ms = int(ground_truth.get("timeout_ms", timeout_ms))
        if "cmd" in ground_truth:
            files = dict(extra_files or {})
            files[str(ground_truth.get("solution_file", "solution.c" if lang == "c" else "solution.py"))] = code
            return 1.0 if verifier.run_job(str(ground_truth["cmd"]), files, timeout_ms).passed else 0.0
    else:
        test_code = str(ground_truth)
        extra_files = info.get("files")

    if lang == "c":
        score, _ = verifier.verify_c_gcc(code, test_code, extra_files=extra_files, timeout_ms=timeout_ms)
    else:
        score, _ = verifier.verify_python_pytest(code, test_code, extra_files=extra_files, timeout_ms=timeout_ms)
    return score


def _run_self_test() -> int:
    print("[self-test] Launching /dev/kvm Linux microVM snapshot pool (2 workers)...")
    with MantyqCodeVerifier(pool_size=2) as v:
        py_test = (
            "from solution import fib\n"
            "def test_fib():\n"
            "    assert [fib(i) for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13]\n"
        )
        # 1. Passing multi-file pytest
        s, o = v.verify_python_pytest(
            "from helper import add\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n): a, b = b, add(a, b)\n    return a\n",
            py_test,
            extra_files={"helper.py": "def add(x, y): return x + y\n"},
        )
        assert s == 1.0 and o.passed, f"pytest pass failed: {o}"
        print(f"[PASS 1] pytest_multifile_pass    score={s} exec={o.exec_ms:.2f}ms reset={o.reset_ms:.3f}ms dirty={o.dirty_pages}")

        # 2. Failing pytest
        s, o = v.verify_python_pytest("def fib(n): return n\n", py_test)
        assert s == 0.0 and o.status == MANTYQ_OK and o.exit_code != 0, f"pytest fail unexpected: {o}"
        print(f"[PASS 2] pytest_wrong_answer      score={s} exit={o.exit_code} reset={o.reset_ms:.3f}ms")

        # 3. Python syntax error
        s, o = v.verify_python_pytest("def fib(n):\n    return ((((\n", py_test)
        assert s == 0.0 and o.status == MANTYQ_OK and o.exit_code != 0, f"pytest syntax unexpected: {o}"
        print(f"[PASS 3] pytest_syntax_error      score={s} exit={o.exit_code} reset={o.reset_ms:.3f}ms")

        # 4. Python infinite loop timeout
        s, o = v.verify_python_pytest("def fib(n):\n    while True: pass\n", py_test, timeout_ms=250)
        assert s == 0.0 and o.status == MANTYQ_SANDBOX_TIMEOUT, f"pytest timeout unexpected: {o}"
        print(f"[PASS 4] pytest_inf_loop_timeout  score={s} status={o.status} exec={o.exec_ms:.1f}ms reset={o.reset_ms:.3f}ms")

        # 5. Passing multi-file C11 gcc compile + unit test
        c_hdr = "#pragma once\n#include <stdint.h>\nuint32_t next_pow2(uint32_t x);\n"
        c_sol = (
            '#include "sol.h"\n'
            "uint32_t next_pow2(uint32_t x) {\n"
            "    if (x <= 1u) return 1u;\n"
            "    x--; x |= x >> 1; x |= x >> 2; x |= x >> 4; x |= x >> 8; x |= x >> 16;\n"
            "    return x + 1u;\n"
            "}\n"
        )
        c_test = (
            '#include "sol.h"\n#include <assert.h>\n#include <stdio.h>\n'
            "int main(void) {\n"
            "    assert(next_pow2(0u) == 1u); assert(next_pow2(1u) == 1u);\n"
            "    assert(next_pow2(5u) == 8u); assert(next_pow2(1024u) == 1024u);\n"
            '    puts("C11_OK"); return 0;\n'
            "}\n"
        )
        s, o = v.verify_c_gcc(c_sol, c_test, extra_files={"sol.h": c_hdr})
        assert s == 1.0 and "C11_OK" in o.output, f"gcc pass failed: {o}"
        print(f"[PASS 5] gcc_c11_multifile_pass   score={s} exec={o.exec_ms:.2f}ms reset={o.reset_ms:.3f}ms dirty={o.dirty_pages}")

        # 6. C11 segfaulting solution
        c_segv = '#include "sol.h"\nuint32_t next_pow2(uint32_t x) { volatile int *p = 0; return (uint32_t)(*p + (int)x); }\n'
        s, o = v.verify_c_gcc(c_segv, c_test, extra_files={"sol.h": c_hdr})
        assert s == 0.0 and o.exit_code == 139, f"gcc segv unexpected: {o}"
        print(f"[PASS 6] gcc_c11_segfault         score={s} exit={o.exit_code} reset={o.reset_ms:.3f}ms")

        # 7. C11 memory + fork bomb containment
        c_bomb = (
            '#include "sol.h"\n#include <stdlib.h>\n#include <unistd.h>\n'
            "uint32_t next_pow2(uint32_t x) {\n"
            "    for (int i = 0; i < 128; ++i) { if (fork() == 0) { for (;;) { void *p = malloc(1<<20); if (p) ((char*)p)[0]=1; } } }\n"
            "    for (;;) {}\n"
            "    return x;\n"
            "}\n"
        )
        s, o = v.verify_c_gcc(c_bomb, c_test, extra_files={"sol.h": c_hdr}, timeout_ms=400)
        assert s == 0.0, f"fork bomb must score 0.0: {o}"
        print(f"[PASS 7] gcc_fork_mem_bomb        score={s} status={o.status} dirty={o.dirty_pages} reset={o.reset_ms:.3f}ms")

        # 8. Filesystem tamper + clean wipe verification (on single dedicated worker)
        with MantyqCodeVerifier(pool_size=1) as v1:
            o_tamper = v1.run_job(
                "echo PWNED > /work/leak.txt && echo POISON >> /etc/hosts && mkdir -p /tmp/evil && touch /tmp/evil/x",
                files={"seed.txt": "hello"},
            )
            assert o_tamper.passed, f"tamper setup failed: {o_tamper}"
            o_check = v1.run_job(
                "test ! -e /work/leak.txt && test ! -e /work/seed.txt && test ! -e /tmp/evil && ! grep -q POISON /etc/hosts && echo ZERO_BLEED",
                files={},
            )
            assert o_check.passed and "ZERO_BLEED" in o_check.output, f"state bleed detected: {o_check}"
            print(f"[PASS 8] fs_tamper_zero_bleed     out=ZERO_BLEED reset={o_check.reset_ms:.3f}ms dirty={o_check.dirty_pages}")

        # 9. Drop-in veRL compute_score() API for both Python and C11
        sc_py = compute_score("mbpp_python", "```python\ndef fib(n):\n    return n if n < 2 else fib(n-1)+fib(n-2)\n```", py_test, {"verifier": v})
        sc_c = compute_score("humaneval_c11", f"```c\n{c_sol}```", {"test_code": c_test, "files": {"sol.h": c_hdr}}, {"verifier": v, "language": "c"})
        assert sc_py == 1.0 and sc_c == 1.0, f"compute_score failed: py={sc_py} c={sc_c}"
        print(f"[PASS 9] verl_compute_score_api   python={sc_py} c11={sc_c}")

    print("=== VERL SANDBOX REWARD SELF-TEST: 9/9 PASSED ===")
    return 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(_run_self_test())
    print("Usage: python3 outer/verl_sandbox_reward.py --self-test")
