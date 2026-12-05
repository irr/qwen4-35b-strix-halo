"""Samples the Radeon iGPU while a request runs: shader clock, package power, edge temperature,
and the kernel's compact_stall counter (memory-compaction stalls, a sign of RAM pressure)."""

from __future__ import annotations

import re
import statistics
import threading
from pathlib import Path
from typing import Any


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _amdgpu_hwmon() -> Path | None:
    for d in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        if _read(d / "name") == "amdgpu":
            return d
    return None


def _amdgpu_sclk_file() -> Path | None:
    for f in sorted(Path("/sys/class/drm").glob("card*/device/pp_dpm_sclk")):
        return f
    return None


def _compact_stall() -> int:
    for line in _read(Path("/proc/vmstat")).splitlines():
        if line.startswith("compact_stall "):
            return int(line.split()[1])
    return 0


class TelemetrySampler:
    def __init__(self, interval: float = 0.25) -> None:
        self.interval = interval
        self.hwmon = _amdgpu_hwmon()
        self.sclk_file = _amdgpu_sclk_file()
        self.sclk: list[int] = []
        self.ppt_w: list[float] = []
        self.temp_c: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cs0 = 0

    def start(self) -> None:
        self._cs0 = _compact_stall()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if self.sclk_file is not None:
                for line in _read(self.sclk_file).splitlines():
                    if "*" in line:
                        m = re.search(r"(\d+)\s*Mhz", line, re.IGNORECASE)
                        if m:
                            self.sclk.append(int(m.group(1)))
            if self.hwmon is not None:
                p = _read(self.hwmon / "power1_input")
                if p.isdigit():
                    self.ppt_w.append(int(p) / 1e6)
                t = _read(self.hwmon / "temp1_input")
                if t.isdigit():
                    self.temp_c.append(int(t) / 1e3)
            self._stop.wait(self.interval)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return {
            "sclk_median_mhz": int(statistics.median(self.sclk)) if self.sclk else None,
            "sclk_min_mhz": min(self.sclk) if self.sclk else None,
            "sclk_max_mhz": max(self.sclk) if self.sclk else None,
            "ppt_median_w": round(statistics.median(self.ppt_w), 1) if self.ppt_w else None,
            "ppt_max_w": round(max(self.ppt_w), 1) if self.ppt_w else None,
            "temp_max_c": round(max(self.temp_c), 1) if self.temp_c else None,
            "compact_stall_delta": _compact_stall() - self._cs0,
        }
