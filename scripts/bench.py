"""Runs a command and prints how long it took and the most memory it used.

    python scripts/bench.py target/release/lolusom keydiff a.parquet b.parquet

Needs only the standard library.
"""

import shutil
import subprocess
import sys
import time


def peak_memory(process: subprocess.Popen[bytes]) -> int:
    """Waits for the process and returns its peak memory in bytes."""
    if sys.platform != "win32":
        import os

        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        # macOS counts bytes, Linux counts KiB.
        return usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)

    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in (
                "PeakWorkingSetSize",
                "WorkingSetSize",
                "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage",
                "PagefileUsage",
                "PeakPagefileUsage",
            )
        ]

    process.wait()
    counters = Counters(cb=ctypes.sizeof(Counters))
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    # The handle stays open after the process ends, and so do its counters.
    if not query(int(process._handle), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.PeakWorkingSetSize


def main() -> int:
    program = shutil.which(sys.argv[1])
    if program is None:
        sys.exit(f"cannot find {sys.argv[1]}")
    start = time.perf_counter()
    process = subprocess.Popen([program, *sys.argv[2:]])
    peak = peak_memory(process)
    seconds = time.perf_counter() - start
    print(f"== {seconds:.1f} s, peak {peak / 2**20:.0f} MiB", flush=True)
    return process.returncode


if __name__ == "__main__":
    sys.exit(main())
