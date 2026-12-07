"""Native NVML Controller via Python ctypes (Zero External Dependencies).

Loads nvml.dll (Windows) or libnvidia-ml.so.1 (Linux) directly for sub-millisecond
GPU telemetry and core-clock locking (nvmlDeviceSetGpuLockedClocks / Reset).
"""
from __future__ import annotations

import ctypes
import os
import sys
import time
from typing import Any

NVML_SUCCESS = 0
NVML_TEMPERATURE_GPU = 0
NVML_CLOCK_SM = 1


class NVMLError(RuntimeError):
    pass


def _load_nvml() -> ctypes.CDLL:
    if os.name == "nt":
        candidates = [
            "nvml.dll",
            os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvml.dll"),
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        ]
    else:
        candidates = ["libnvidia-ml.so.1", "libnvidia-ml.so"]
    last_err: Exception | None = None
    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError as e:
            last_err = e
    raise NVMLError(f"Could not load NVML library ({candidates}): {last_err}")


class NVMLController:
    def __init__(self, gpu_index: int = 0) -> None:
        self.gpu_index = gpu_index
        self._lib: ctypes.CDLL | None = None
        self._handle = ctypes.c_void_p()
        self._initialized = False

    def _check(self, rc: int, op: str) -> None:
        if rc != NVML_SUCCESS:
            msg = f"NVML {op} failed with code {rc}"
            if self._lib and hasattr(self._lib, "nvmlErrorString"):
                self._lib.nvmlErrorString.restype = ctypes.c_char_p
                err = self._lib.nvmlErrorString(rc)
                if err:
                    msg = f"NVML {op} failed: {err.decode(errors='replace')} (code {rc})"
            raise NVMLError(msg)

    def init(self) -> None:
        if self._initialized:
            return
        self._lib = _load_nvml()
        self._check(self._lib.nvmlInit_v2(), "nvmlInit_v2")
        self._check(
            self._lib.nvmlDeviceGetHandleByIndex_v2(
                ctypes.c_uint(self.gpu_index), ctypes.byref(self._handle)
            ),
            "nvmlDeviceGetHandleByIndex_v2",
        )
        self._initialized = True

    def shutdown(self) -> None:
        if not self._initialized:
            return
        try:
            self.unlock_clock()
        except Exception:
            pass
        try:
            if self._lib:
                self._lib.nvmlShutdown()
        finally:
            self._initialized = False

    def __enter__(self) -> "NVMLController":
        self.init()
        return self

    def __exit__(self, *_: Any) -> None:
        self.shutdown()

    def get_name(self) -> str:
        assert self._lib and self._initialized
        buf = ctypes.create_string_buffer(96)
        self._check(self._lib.nvmlDeviceGetName(self._handle, buf, ctypes.c_uint(96)), "nvmlDeviceGetName")
        return buf.value.decode(errors="replace")

    def get_driver_version(self) -> str:
        if not (self._lib and self._initialized):
            return "unknown"
        try:
            buf = ctypes.create_string_buffer(80)
            self._check(self._lib.nvmlSystemGetDriverVersion(buf, ctypes.c_uint(80)), "nvmlSystemGetDriverVersion")
            return buf.value.decode(errors="replace")
        except Exception:
            return "unknown"

    def get_nvml_version(self) -> str:
        if not (self._lib and self._initialized):
            return "unknown"
        try:
            buf = ctypes.create_string_buffer(80)
            self._check(self._lib.nvmlSystemGetNVMLVersion(buf, ctypes.c_uint(80)), "nvmlSystemGetNVMLVersion")
            return buf.value.decode(errors="replace")
        except Exception:
            return "unknown"

    def get_power_w(self) -> float:
        assert self._lib and self._initialized
        mw = ctypes.c_uint()
        self._check(self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(mw)), "nvmlDeviceGetPowerUsage")
        return mw.value / 1000.0

    def get_temp_c(self) -> int:
        assert self._lib and self._initialized
        temp = ctypes.c_uint()
        self._check(
            self._lib.nvmlDeviceGetTemperature(self._handle, ctypes.c_uint(NVML_TEMPERATURE_GPU), ctypes.byref(temp)),
            "nvmlDeviceGetTemperature",
        )
        return int(temp.value)

    def get_sm_clock_mhz(self) -> int:
        assert self._lib and self._initialized
        mhz = ctypes.c_uint()
        self._check(
            self._lib.nvmlDeviceGetClockInfo(self._handle, ctypes.c_uint(NVML_CLOCK_SM), ctypes.byref(mhz)),
            "nvmlDeviceGetClockInfo",
        )
        return int(mhz.value)

    def get_max_sm_clock_mhz(self) -> int:
        assert self._lib and self._initialized
        mhz = ctypes.c_uint()
        try:
            self._check(
                self._lib.nvmlDeviceGetMaxClockInfo(self._handle, ctypes.c_uint(NVML_CLOCK_SM), ctypes.byref(mhz)),
                "nvmlDeviceGetMaxClockInfo",
            )
            return int(mhz.value) if mhz.value > 0 else 2400
        except NVMLError:
            return 2400

    def lock_clock(self, max_mhz: int, min_mhz: int = 210) -> float:
        """Lock GPU SM clock range [min_mhz, max_mhz]. Returns call latency in ms."""
        assert self._lib and self._initialized
        t0 = time.perf_counter()
        rc = self._lib.nvmlDeviceSetGpuLockedClocks(
            self._handle, ctypes.c_uint(int(min_mhz)), ctypes.c_uint(int(max_mhz))
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._check(rc, f"nvmlDeviceSetGpuLockedClocks({min_mhz}, {max_mhz})")
        return dt_ms

    def unlock_clock(self) -> float:
        """Reset GPU locked clocks to default dynamic boost. Returns call latency in ms."""
        assert self._lib and self._initialized
        t0 = time.perf_counter()
        rc = self._lib.nvmlDeviceResetGpuLockedClocks(self._handle)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._check(rc, "nvmlDeviceResetGpuLockedClocks")
        return dt_ms


if __name__ == "__main__":
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    with NVMLController(idx) as nvml:
        print(f"GPU {idx}: {nvml.get_name()}")
        print(f"Telemetry: {nvml.get_power_w():.2f} W | {nvml.get_temp_c()} C | SM {nvml.get_sm_clock_mhz()} MHz")
        try:
            t_lock = nvml.lock_clock(1500, 210)
            clk_locked = nvml.get_sm_clock_mhz()
            t_unlock = nvml.unlock_clock()
            print(f"lock_clock(1500) latency:   {t_lock:.3f} ms (SM={clk_locked} MHz)")
            print(f"unlock_clock() latency:     {t_unlock:.3f} ms")
        except NVMLError as e:
            print(f"Clock lock test skipped (run as Administrator): {e}")
