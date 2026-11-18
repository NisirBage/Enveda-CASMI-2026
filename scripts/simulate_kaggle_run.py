"""Run a Kaggle notebook source offline, under the competition's constraints, and measure it.

Inside the child process: network sockets raise, any `rdkit` import raises, subprocess/os.system calls (e.g. pip install)
raise. Inputs are only CASMI_INPUT_ROOT (competition data + the bundle dataset); output goes to CASMI_WORKING_DIR. The
process is started with -I -B (no bytecode written into the read-only-in-Kaggle inputs; isolated: no user site, no script directory, no PYTHON* variables), so the project's src/ is
not importable and the notebook must use the bundled `casmi` package.

Usage:  python scripts/simulate_kaggle_run.py --notebook kaggle/casmi_submission_v3.py --input <dir> --working <dir> --report <json>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

CHILD = r'''
import builtins, ctypes, os, runpy, socket, subprocess, sys, time
from ctypes import wintypes

class _Blocked(Exception):
    pass

def _no_net(*a, **k):
    raise _Blocked("network access attempted")
socket.socket = _no_net
socket.create_connection = _no_net
socket.getaddrinfo = _no_net

class _NoRDKit:
    def find_spec(self, name, path=None, target=None):
        if name == "rdkit" or name.startswith("rdkit."):
            raise ImportError("RDKit is blocked in the simulated Kaggle run")
        return None
sys.meta_path.insert(0, _NoRDKit())

def _no_proc(*a, **k):
    raise _Blocked("subprocess/os.system attempted")
subprocess.Popen = _no_proc
os.system = _no_proc

def peak_mb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        raise OSError(ctypes.get_last_error())
    return pmc.PeakWorkingSetSize / 2**20, pmc.PeakPagefileUsage / 2**20

t0 = time.time()
status = "ok"
try:
    os.chdir(os.environ["CASMI_WORKING_DIR"])
    runpy.run_path(sys.argv[1], run_name="__main__")
except BaseException as e:
    status = f"{type(e).__name__}: {e}"
ws, commit = peak_mb()
print("SIMRESULT " + __import__("json").dumps({"status": status, "wall_seconds": round(time.time() - t0, 1),
      "peak_working_set_mb": round(ws, 1), "peak_commit_mb": round(commit, 1),
      "rdkit_loaded": any(m == "rdkit" or m.startswith("rdkit.") for m in sys.modules)}), flush=True)
'''


def dir_bytes(d: str) -> int:
    return sum(os.path.getsize(os.path.join(p, f)) for p, _, fs in os.walk(d) for f in fs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--working", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()
    os.makedirs(args.working, exist_ok=True)
    if os.listdir(args.working):
        raise SystemExit(f"{args.working} must be empty")
    tmpd = os.path.join(args.working, "..", "tmp")
    os.makedirs(tmpd, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update({"CASMI_INPUT_ROOT": os.path.abspath(args.input), "CASMI_WORKING_DIR": os.path.abspath(args.working),
                "TMP": os.path.abspath(tmpd), "TEMP": os.path.abspath(tmpd)})
    child = os.path.join(os.path.abspath(tmpd), "sim_child.py")
    open(child, "w").write(CHILD)
    in_before = dir_bytes(args.input)
    t0 = time.time()
    r = subprocess.run([sys.executable, "-I", "-B", child, os.path.abspath(args.notebook)], env=env, capture_output=True, text=True,
                       cwd=os.path.abspath(args.working))
    wall = time.time() - t0
    os.remove(child)
    line = next((l for l in r.stdout.splitlines() if l.startswith("SIMRESULT ")), None)
    rep = json.loads(line[10:]) if line else {"status": f"no result line; exit {r.returncode}"}
    rep.update({"exit_code": r.returncode, "process_wall_seconds": round(wall, 1),
                "working_dir_bytes": dir_bytes(args.working), "temp_dir_bytes": dir_bytes(tmpd),
                "input_dir_bytes": in_before, "input_unchanged_bytes": dir_bytes(args.input) == in_before,
                "stdout_tail": r.stdout[-3000:], "stderr_tail": r.stderr[-3000:]})
    json.dump(rep, open(args.report, "w"), indent=2)
    print(json.dumps({k: v for k, v in rep.items() if not k.endswith("_tail")}, indent=2))
    print(rep["stdout_tail"][-1500:])
    if rep.get("status") != "ok" or r.returncode != 0:
        print(rep["stderr_tail"])
        sys.exit(1)


if __name__ == "__main__":
    main()
