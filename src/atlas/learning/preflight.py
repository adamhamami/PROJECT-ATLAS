"""Hardware preflight for offline fine-tuning experiments; does not launch training."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class FineTunePreflightReport:
    status: str
    gpu_visible: bool
    gpu_total_gb: float | None
    gpu_free_gb: float | None
    minimum_vram_gb: float
    ram_available_gb: float | None
    minimum_ram_gb: float
    notes: tuple[str, ...]

    def to_dict(self):
        return asdict(self)


class FineTunePreflight:
    @staticmethod
    def _available_ram_gb() -> float | None:
        try:
            if os.name == "nt":

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                status = MEMORYSTATUSEX()
                status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                    return status.ullAvailPhys / (1024**3)
                return None
            sysconf = getattr(os, "sysconf", None)
            if not callable(sysconf):
                return None
            available_pages = int(sysconf("SC_AVPHYS_PAGES"))
            page_size = int(sysconf("SC_PAGE_SIZE"))
            return available_pages * page_size / (1024**3)
        except (AttributeError, OSError, ValueError):
            return None

    def run(
        self, minimum_vram_gb: float = 7.0, minimum_ram_gb: float = 8.0
    ) -> FineTunePreflightReport:
        ram_available = self._available_ram_gb()
        executable = shutil.which("nvidia-smi")
        if not executable:
            return FineTunePreflightReport(
                "BLOCKED_NO_GPU_TELEMETRY",
                False,
                None,
                None,
                minimum_vram_gb,
                ram_available,
                minimum_ram_gb,
                (
                    "nvidia-smi is unavailable in this environment; "
                    "no GPU training feasibility claim can be made.",
                ),
            )
        try:
            completed = subprocess.run(
                [
                    executable,
                    "--query-gpu=memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            first_line = completed.stdout.strip().splitlines()[0]
            total_mib, free_mib = [float(value.strip()) for value in first_line.split(",", 1)]
        except Exception as exc:
            return FineTunePreflightReport(
                "BLOCKED_GPU_QUERY_FAILED",
                False,
                None,
                None,
                minimum_vram_gb,
                ram_available,
                minimum_ram_gb,
                (f"GPU telemetry query failed: {type(exc).__name__}: {exc}",),
            )
        total_gb, free_gb = total_mib / 1024, free_mib / 1024
        if free_gb < minimum_vram_gb:
            return FineTunePreflightReport(
                "BLOCKED_INSUFFICIENT_FREE_VRAM",
                True,
                total_gb,
                free_gb,
                minimum_vram_gb,
                ram_available,
                minimum_ram_gb,
                (
                    "Free VRAM is below the conservative preflight threshold.",
                    "This check is necessary but not sufficient to guarantee QLoRA success.",
                ),
            )
        if ram_available is None or ram_available < minimum_ram_gb:
            return FineTunePreflightReport(
                "BLOCKED_INSUFFICIENT_OR_UNKNOWN_RAM",
                True,
                total_gb,
                free_gb,
                minimum_vram_gb,
                ram_available,
                minimum_ram_gb,
                (
                    "Available system RAM is below the conservative threshold "
                    "or could not be measured.",
                ),
            )
        return FineTunePreflightReport(
            "POC_REQUIRED",
            True,
            total_gb,
            free_gb,
            minimum_vram_gb,
            ram_available,
            minimum_ram_gb,
            (
                "VRAM and RAM thresholds passed, but a measured small-batch "
                "QLoRA proof-of-concept is still mandatory.",
            ),
        )
