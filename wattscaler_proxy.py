r"""WattScaler Phase-Aware Streaming Proxy & 3-Way Long-Prompt RAG Benchmark.

Transparent HTTP streaming proxy on http://127.0.0.1:11435 -> Ollama http://127.0.0.1:11434.
Unlocks GPU SM clocks during compute-bound prefill and locks to knee_mhz (default 1500 MHz)
on the first streamed token for memory-bound decode using sub-millisecond native NVML.

Usage (Run PowerShell as Administrator for NVML clock locking):
  python F:\wattscaler\wattscaler_proxy.py --knee 1500
  python F:\wattscaler\wattscaler_proxy.py --phase-bench --model llama3.1:8b --knee 1500
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import statistics
import subprocess
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from nvml_ctrl import NVMLController, NVMLError

UPSTREAM_HOST = "127.0.0.1"
UPSTREAM_PORT = 11434
PROFILE_PATH = Path(__file__).resolve().parent / "wattscaler_profile.json"


def _build_rag_prompt() -> str:
    section = (
        "FACILITY COMPLIANCE & INVENTORY LOG ENTRY: Warehouse Sector 4B Cold-Chain HVAC unit #12 "
        "recorded compressor draw at 11.4A on Circuit B-15A during peak afternoon dock loading. "
        "Automated barcode scanners processed 1,482 pharmaceutical pallets under FDA 21 CFR Part 11 "
        "audit logging with zero cloud egress permitted. Local edge inference nodes must summarize "
        "shift anomalies, flag temperature excursions above 4.0C, verify badge access logs against "
        "HIPAA-adjacent clinic transfer manifests, and maintain strict thermal and acoustic limits "
        "below 175W continuous GPU power draw to avoid tripping the 15A branch breaker. "
    )
    # ~2,500 tokens of realistic warehouse/clinical document context with per-run cache-busting nonce
    nonce = f"[RequestID: {uuid.uuid4().hex}]\n"
    doc = "\n".join(f"[Record {i:02d}] {section}" for i in range(1, 29))
    return (
        f"{nonce}"
        "You are an on-premise clinical warehouse operations assistant. Read the following "
        "facility records carefully and produce a concise 5-bullet executive risk summary covering "
        "electrical load, cold-chain compliance, and local AI power governance:\n\n"
        f"{doc}\n\nExecutive Summary:\n"
    )


def _extract_prompt_chars(body: bytes) -> int:
    try:
        obj = json.loads(body.decode("utf-8", errors="ignore"))
        if isinstance(obj.get("prompt"), str):
            return len(obj["prompt"])
        msgs = obj.get("messages")
        if isinstance(msgs, list):
            return sum(len(str(m.get("content") or "")) for m in msgs if isinstance(m, dict))
    except Exception:
        pass
    return 9999


class PhaseController:
    """3-State Dual-Knee NVML Controller: IDLE (unlocked) / PREFILL (prefill_knee) / DECODE (decode_knee)."""

    def __init__(
        self,
        nvml: NVMLController,
        knee_mhz: int = 1500,
        prefill_knee_mhz: int | None = 2250,
        min_mhz: int = 210,
        short_prompt_chars: int = 1200,
    ) -> None:
        self.nvml = nvml
        self.knee_mhz = knee_mhz
        self.prefill_knee_mhz = prefill_knee_mhz
        self.min_mhz = min_mhz
        self.short_prompt_chars = short_prompt_chars
        self._lock = threading.Lock()
        self.prefill_inflight = 0
        self.peak_prefill_inflight = 0
        self.active_requests = 0
        self.phase = "IDLE"
        self.phase_switches = 0
        self.last_switch_ms = 0.0
        self.last_tpw = 0.0
        self.thermal_throttles = 0
        self._current_lock_mhz: int | None = None
        self.started_at = time.time()
        self.nvml_ok = True
        self._degraded_logged = False
        self._gpu_name = self._safe_read(lambda: self.nvml.get_name(), "unknown")
        self._driver_version = self._safe_read(lambda: self.nvml.get_driver_version(), "unknown")

    def _mark_degraded(self, op: str, err: Exception) -> None:
        self.nvml_ok = False
        if not self._degraded_logged:
            self._degraded_logged = True
            print(f"[WattScaler Fail-Open] NVML {op} degraded ({err}); continuing proxy pass-through.", flush=True)

    def _safe_read(self, fn: Any, default: Any) -> Any:
        try:
            return fn()
        except Exception as e:
            self._mark_degraded("read", e)
            return default

    def _safe_unlock(self) -> None:
        try:
            self.last_switch_ms = self.nvml.unlock_clock()
            self._current_lock_mhz = None
            self.phase_switches += 1
        except Exception as e:
            self._mark_degraded("unlock_clock", e)

    def _safe_lock(self, target_mhz: int) -> None:
        try:
            self.last_switch_ms = self.nvml.lock_clock(target_mhz, self.min_mhz)
            self._current_lock_mhz = target_mhz
            self.phase_switches += 1
        except Exception as e:
            self._mark_degraded("lock_clock", e)

    def _apply_target_async(self, target_mhz: int | None) -> None:
        if target_mhz is None:
            threading.Thread(target=self._safe_unlock, daemon=True).start()
        else:
            threading.Thread(target=self._safe_lock, args=(target_mhz,), daemon=True).start()

    def on_request_start(self, prompt_chars: int = 9999) -> bool:
        """Returns True if this request counts as a long prefill that triggered prefill boost."""
        is_long = prompt_chars >= self.short_prompt_chars
        action_needed = False
        target_mhz: int | None = None
        with self._lock:
            self.active_requests += 1
            if is_long:
                self.prefill_inflight += 1
                if self.prefill_inflight > self.peak_prefill_inflight:
                    self.peak_prefill_inflight = self.prefill_inflight
                self.phase = "PREFILL"
                target_mhz = self.prefill_knee_mhz
                if self._current_lock_mhz != target_mhz:
                    self._current_lock_mhz = target_mhz
                    action_needed = True
            else:
                # Short prompt: stay at decode_knee_mhz (never boost)
                if self.prefill_inflight == 0:
                    self.phase = "DECODE"
                    target_mhz = self.knee_mhz
                    if self._current_lock_mhz != target_mhz:
                        self._current_lock_mhz = target_mhz
                        action_needed = True
        if action_needed:
            self._apply_target_async(target_mhz)
        return is_long

    def on_first_token(self, is_long: bool = True) -> None:
        with self._lock:
            if is_long and self.prefill_inflight > 0:
                self.prefill_inflight -= 1
            if self.prefill_inflight == 0 and self.active_requests > 0 and self.phase != "DECODE":
                self.phase = "DECODE"
                if self._current_lock_mhz != self.knee_mhz:
                    self._safe_lock(self.knee_mhz)

    def on_request_end(self, saw_first_token: bool, is_long: bool = True) -> None:
        with self._lock:
            if is_long and not saw_first_token and self.prefill_inflight > 0:
                self.prefill_inflight -= 1
            if self.active_requests > 0:
                self.active_requests -= 1
            if self.active_requests == 0:
                if self.phase != "IDLE":
                    self.phase = "IDLE"
                    if self._current_lock_mhz is not None:
                        self._safe_unlock()
            elif self.prefill_inflight == 0 and self.phase != "DECODE":
                self.phase = "DECODE"
                if self._current_lock_mhz != self.knee_mhz:
                    self._safe_lock(self.knee_mhz)

    def step_down_thermal(self, temp_c: int, max_temp_c: int) -> None:
        with self._lock:
            new_knee = max(600, self.knee_mhz - 150)
            if new_knee < self.knee_mhz:
                old_knee = self.knee_mhz
                self.knee_mhz = new_knee
                self.thermal_throttles += 1
                print(
                    f"[ThermalWatchdog] GPU {temp_c}C >= {max_temp_c}C: "
                    f"stepping decode clock {old_knee} -> {new_knee} MHz",
                    flush=True,
                )
                if self.phase == "DECODE":
                    self._safe_lock(self.knee_mhz)

    def healthz(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "nvml_status": "ok" if self.nvml_ok else "degraded_fail_open",
                "nvml_ok": self.nvml_ok,
                "gpu": self._gpu_name,
                "driver_version": self._driver_version,
                "temp_c": self._safe_read(lambda: self.nvml.get_temp_c(), 0),
                "uptime_s": round(time.time() - self.started_at, 1),
            }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "phase": self.phase,
                "prefill_inflight": self.prefill_inflight,
                "active_requests": self.active_requests,
                "prefill_knee_mhz": self.prefill_knee_mhz,
                "knee_mhz": self.knee_mhz,
                "sm_clock_mhz": self._safe_read(lambda: self.nvml.get_sm_clock_mhz(), 0),
                "power_w": round(self._safe_read(lambda: self.nvml.get_power_w(), 0.0), 2),
                "temp_c": self._safe_read(lambda: self.nvml.get_temp_c(), 0),
                "phase_switches": self.phase_switches,
                "thermal_throttles": self.thermal_throttles,
                "tokens_per_watt": round(self.last_tpw, 4),
                "last_switch_ms": round(self.last_switch_ms, 3),
                "nvml_status": "ok" if self.nvml_ok else "degraded_fail_open",
            }

    def prometheus_metrics(self) -> str:
        s = self.stats()
        lines = [
            "# HELP wattscaler_gpu_power_watts Live NVIDIA GPU power draw in watts",
            "# TYPE wattscaler_gpu_power_watts gauge",
            f"wattscaler_gpu_power_watts {s['power_w']}",
            "# HELP wattscaler_gpu_temp_celsius Live NVIDIA GPU temperature in Celsius",
            "# TYPE wattscaler_gpu_temp_celsius gauge",
            f"wattscaler_gpu_temp_celsius {s['temp_c']}",
            "# HELP wattscaler_sm_clock_mhz Live NVIDIA GPU SM clock in MHz",
            "# TYPE wattscaler_sm_clock_mhz gauge",
            f"wattscaler_sm_clock_mhz {s['sm_clock_mhz']}",
            "# HELP wattscaler_phase_switches_total Total NVML prefill/decode clock switches",
            "# TYPE wattscaler_phase_switches_total counter",
            f"wattscaler_phase_switches_total {s['phase_switches']}",
            "# HELP wattscaler_tokens_per_watt Most recent measured inference tokens per watt",
            "# TYPE wattscaler_tokens_per_watt gauge",
            f"wattscaler_tokens_per_watt {s['tokens_per_watt']}",
            "# HELP wattscaler_thermal_throttles_total Total thermal watchdog step-downs",
            "# TYPE wattscaler_thermal_throttles_total counter",
            f"wattscaler_thermal_throttles_total {s['thermal_throttles']}",
        ]
        return "\n".join(lines) + "\n"


class ThermalWatchdog:
    """Polls GPU temperature every 2s and steps down decode clock by 150 MHz if >= max_temp_c."""

    def __init__(self, ctrl: PhaseController, max_temp_c: int = 78, interval_s: float = 2.0) -> None:
        self.ctrl = ctrl
        self.max_temp_c = max_temp_c
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                t = self.ctrl.nvml.get_temp_c()
                if t >= self.max_temp_c:
                    self.ctrl.step_down_thermal(t, self.max_temp_c)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)


def _chunk_has_token(line: bytes) -> bool:
    if not line.startswith(b"data:"):
        return False
    payload = line[5:].strip()
    if not payload or payload == b"[DONE]":
        return False
    try:
        obj = json.loads(payload.decode("utf-8", errors="ignore"))
        choices = obj.get("choices") or []
        if choices:
            c0 = choices[0]
            if c0.get("text"):
                return True
            delta = c0.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                return True
        # Anthropic SSE streaming messages
        if obj.get("type") == "content_block_delta":
            d = obj.get("delta") or {}
            if d.get("text") or d.get("thinking"):
                return True
    except Exception:
        return False
    return False


def _is_infer_path(path: str) -> bool:
    p = path.split("?", 1)[0].rstrip("/")
    return p.endswith(("/v1/completions", "/v1/chat/completions", "/v1/messages"))


def _enforce_community_edition(gpu_idx: int, upstream_host: str = "127.0.0.1") -> None:
    """Enforce PolyForm Noncommercial 1.0.0 Community Edition boundaries:
    single-GPU (GPU 0), localhost-only, non-domain-joined / non-cluster evaluation.
    """
    license_msg = (
        "Commercial, multi-GPU, and corporate/network deployments require a WattScaler "
        "Commercial/OEM License.\nContact: Chris Underwood · chris@wattscaler.com · https://wattscaler.com"
    )
    if gpu_idx != 0:
        raise SystemExit(f"[WattScaler Community Edition] Single-GPU evaluation only (--gpu 0).\n{license_msg}")
    if upstream_host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(f"[WattScaler Community Edition] Remote/network upstream '{upstream_host}' is disabled.\n{license_msg}")
    if os.environ.get("USERDNSDOMAIN") or os.environ.get("KUBERNETES_SERVICE_HOST") or os.environ.get("SLURM_JOB_ID"):
        raise SystemExit(f"[WattScaler Community Edition] Corporate domain / cluster environment detected.\n{license_msg}")
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL)
        gpu_count = len([ln for ln in out.splitlines() if ln.strip().startswith("GPU ")])
        if gpu_count > 1:
            raise SystemExit(
                f"[WattScaler Community Edition] {gpu_count} GPUs detected; public build is limited to 1-GPU local evaluation.\n{license_msg}"
            )
    except FileNotFoundError:
        pass
    except SystemExit:
        raise
    except Exception:
        pass


def _parse_upstream(url: str) -> tuple[str, int, str]:
    u = urllib.parse.urlparse(url if "://" in url else f"http://{url}")
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if u.scheme == "https" else 80)
    base = u.path.rstrip("/")
    return host, port, base


def make_proxy_server(
    ctrl: PhaseController,
    listen_host: str = "127.0.0.1",
    listen_port: int = 11435,
    upstream_host: str = UPSTREAM_HOST,
    upstream_port: int = UPSTREAM_PORT,
) -> ThreadingHTTPServer:
    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            if self.path == "/healthz":
                data = json.dumps(ctrl.healthz()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if self.path == "/wattscaler/stats":
                data = json.dumps(ctrl.stats()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if self.path == "/metrics":
                data = ctrl.prometheus_metrics().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self._forward("GET")

        def do_POST(self) -> None:
            self._forward("POST")

        def _forward(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length > 0 else b""
            is_infer = method == "POST" and _is_infer_path(self.path)
            saw_first_token = False
            is_long = True
            if is_infer:
                is_long = ctrl.on_request_start(_extract_prompt_chars(body))
            conn = http.client.HTTPConnection(upstream_host, upstream_port, timeout=300)
            try:
                fwd_headers = {
                    k: v for k, v in self.headers.items()
                    if k.lower() not in ("host", "connection", "transfer-encoding")
                }
                fwd_headers["Host"] = f"{upstream_host}:{upstream_port}"
                fwd_headers["Connection"] = "close"
                conn.request(method, self.path, body=body, headers=fwd_headers)
                resp = conn.getresponse()

                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    if k.lower() in ("transfer-encoding", "connection", "content-length"):
                        continue
                    self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()

                while True:
                    line = resp.readline()
                    if not line:
                        break
                    if is_infer and not saw_first_token and _chunk_has_token(line):
                        saw_first_token = True
                        ctrl.on_first_token(is_long)
                    self.wfile.write(line)
                    self.wfile.flush()
            except Exception as e:
                try:
                    err = json.dumps({"error": str(e)}).encode()
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                except Exception:
                    pass
            finally:
                conn.close()
                if is_infer:
                    ctrl.on_request_end(saw_first_token, is_long)

        def log_message(self, *_: Any) -> None:
            return

    return ThreadingHTTPServer((listen_host, listen_port), ProxyHandler)


class NVMLPowerSampler:
    def __init__(self, nvml: NVMLController, interval_s: float = 0.05) -> None:
        self.nvml = nvml
        self.interval_s = interval_s
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append(self.nvml.get_power_w())
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> float:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        return statistics.mean(self.samples) if self.samples else self.nvml.get_power_w()


def _stream_completion(
    host: str,
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    base_path: str = "",
    use_chat: bool = False,
) -> dict[str, float]:
    if use_chat:
        endpoint_path = f"{base_path}/chat/completions" if base_path.endswith("/v1") else f"{base_path}/v1/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "stream": True,
        }
    else:
        endpoint_path = f"{base_path}/completions" if base_path.endswith("/v1") else f"{base_path}/v1/completions"
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "stream": True,
            "options": {"num_ctx": 4096},
        }
    body = json.dumps(payload).encode()
    conn = http.client.HTTPConnection(host, port, timeout=300)
    t0 = time.perf_counter()
    t_first: float | None = None
    tokens = 0
    try:
        conn.request("POST", endpoint_path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read().decode(errors='replace')}")
        while True:
            line = resp.readline()
            if not line:
                break
            if _chunk_has_token(line):
                if t_first is None:
                    t_first = time.perf_counter()
                tokens += 1
    finally:
        conn.close()
    t_end = time.perf_counter()
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = max(t_end - (t_first or t0), 1e-6)
    total_s = max(t_end - t0, 1e-6)
    return {
        "ttft_ms": ttft_s * 1000.0,
        "decode_tps": max(tokens - 1, 1) / decode_s,
        "total_s": total_s,
        "tokens": float(tokens),
    }


def run_sweep_prefill(gpu_idx: int, model: str, decode_knee_mhz: int = 1500) -> int:
    with NVMLController(gpu_idx) as nvml:
        name = nvml.get_name()
        print(f"Prefill Knee Sweep on GPU {gpu_idx}: {name} ({model}, ~2.5k-tok cache-busted prompt)")
        _stream_completion(UPSTREAM_HOST, UPSTREAM_PORT, model, _build_rag_prompt(), 4)

        candidates: list[int | None] = [None, 2400, 2250, 2100, 1950]
        rows: list[dict[str, Any]] = []
        try:
            for clk in candidates:
                if clk is None:
                    nvml.unlock_clock()
                else:
                    nvml.lock_clock(clk, 210)
                time.sleep(0.2)

                ttfts, watts = [], []
                for _ in range(2):
                    sampler = NVMLPowerSampler(nvml, interval_s=0.05)
                    sampler.start()
                    try:
                        m = _stream_completion(UPSTREAM_HOST, UPSTREAM_PORT, model, _build_rag_prompt(), 4)
                    finally:
                        avg_w = sampler.stop()
                    ttfts.append(m["ttft_ms"])
                    watts.append(avg_w)
                avg_ttft = statistics.mean(ttfts)
                avg_w = statistics.mean(watts)
                lbl = f"{clk} MHz" if clk else "Unlocked"
                rows.append({"clock_mhz": clk, "label": lbl, "ttft_ms": avg_ttft, "watts": avg_w})
        finally:
            nvml.unlock_clock()

        base = rows[0]
        print("\n| Prefill Clock | TTFT (ms) | TTFT vs Stock | Prefill Power (W) | Power Saved |")
        print("|---|---:|---:|---:|---:|")
        best_clk = 2250
        best_score = -1e9
        for r in rows:
            t_pct = ((r["ttft_ms"] - base["ttft_ms"]) / max(base["ttft_ms"], 1e-6)) * 100.0
            p_save = ((base["watts"] - r["watts"]) / max(base["watts"], 1e-6)) * 100.0
            print(f"| **{r['label']}** | {r['ttft_ms']:.1f} | {t_pct:+.1f}% | {r['watts']:.1f} W | {p_save:+.1f}% |")
            if r["clock_mhz"] is not None and t_pct <= 9.0:
                if p_save > best_score:
                    best_score = p_save
                    best_clk = int(r["clock_mhz"])

        profile: dict[str, Any] = {}
        if PROFILE_PATH.exists():
            try:
                profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
            except Exception:
                profile = {}
        profile["gpu"] = name
        profile["model"] = model
        profile["prefill_knee_mhz"] = best_clk
        profile["decode_knee_mhz"] = profile.get("decode_knee_mhz") or profile.get("knee_mhz") or decode_knee_mhz
        profile["knee_mhz"] = profile["decode_knee_mhz"]
        PROFILE_PATH.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        print(f"\nSelected Prefill Knee: {best_clk} MHz (Decode Knee: {profile['decode_knee_mhz']} MHz) -> saved to {PROFILE_PATH}")
        return best_clk


def _write_audit_report(
    gpu_name: str,
    driver_ver: str,
    nvml_ver: str,
    model: str,
    prompt_chars: int,
    max_tokens: int,
    runs: int,
    summary: list[dict[str, Any]],
) -> tuple[Path, Path]:
    base_dir = Path(__file__).resolve().parent
    json_path = base_dir / "wattscaler_audit_report.json"
    html_path = base_dir / "wattscaler_audit_report.html"
    base = summary[0]
    opt = summary[-1]
    watts_saved = max(0.0, base["watts"] - opt["watts"])
    annual_usd = (watts_saved / 1000.0) * 24 * 365 * 0.16 * 1.4
    btu_hr = watts_saved * 3.412
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    report = {
        "schema_version": "1.0",
        "timestamp_utc": ts,
        "gpu": gpu_name,
        "driver_version": driver_ver,
        "nvml_version": nvml_ver,
        "model": model,
        "prompt_chars_est": prompt_chars,
        "prompt_tokens_est": int(round(prompt_chars / 4.0)),
        "max_output_tokens": max_tokens,
        "runs_per_mode": runs,
        "cache_busting": "Enabled (unique per-run UUID nonce prepended to every prompt)",
        "sampling_interval_ms": 50,
        "savings_per_gpu": {
            "watts_saved": round(watts_saved, 1),
            "annual_usd_1_4_pue": round(annual_usd, 0),
            "btu_hr_avoided": round(btu_hr, 1),
        },
        "results": summary,
    }
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    rows_html = []
    for s in summary:
        ttft_pct = ((s["ttft_ms"] - base["ttft_ms"]) / max(base["ttft_ms"], 1e-6)) * 100.0
        tpw_pct = ((s["tpw"] - base["tpw"]) / max(base["tpw"], 1e-6)) * 100.0
        cls = ' class="best"' if s is opt else ""
        rows_html.append(
            f"<tr{cls}><td>{s['label']}</td><td>{s['ttft_ms']:.1f} ms</td><td>{s['decode_tps']:.2f}</td>"
            f"<td>{s['watts']:.1f} W</td><td>{s['joules']:.1f} J</td><td>{s['tpw']:.4f}</td>"
            f"<td>{ttft_pct:+.1f}%</td><td>{tpw_pct:+.1f}%</td></tr>"
        )
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>WattScaler Self-Verifying Audit Report</title>
<style>body{{font-family:Segoe UI,Inter,sans-serif;background:#f8fafc;color:#0f172a;margin:32px}}
.box{{max-width:960px;margin:auto;background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:28px}}
table{{width:100%;border-collapse:collapse;margin-top:16px;font-size:14px}}th,td{{padding:10px;border-bottom:1px solid #e2e8f0;text-align:left}}
th{{background:#f1f5f9;font-size:12px;text-transform:uppercase}}tr.best td{{background:#f0fdf4;color:#15803d;font-weight:700}}
.meta{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;font-size:13px;background:#f8fafc;padding:14px;border-radius:8px;margin:14px 0}}</style></head>
<body><div class="box"><h2>WattScaler — Self-Verifying Silicon Audit Report</h2>
<div class="meta"><div><b>Timestamp (UTC):</b> {ts}</div><div><b>GPU:</b> {gpu_name}</div><div><b>Driver / NVML:</b> {driver_ver} / {nvml_ver}</div>
<div><b>Model:</b> {model}</div><div><b>Prompt / Out Tokens:</b> ~{int(round(prompt_chars/4.0))} / {max_tokens}</div><div><b>Cache Busting:</b> Per-run UUID Nonce</div></div>
<table><thead><tr><th>Mode</th><th>TTFT</th><th>Decode tok/s</th><th>Avg Power</th><th>Total Energy</th><th>Tokens/Watt</th><th>TTFT vs Stock</th><th>Tok/W Gain</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table>
<p style="margin-top:18px"><b>Projected Facility Savings per GPU (1.4 PUE, $0.16/kWh):</b> {watts_saved:.1f} W saved &middot; <b>${annual_usd:,.0f}/yr</b> &middot; <b>{btu_hr:.0f} BTU/hr</b> heat avoided.</p>
<p style="font-size:12px;color:#64748b">Verified locally via 50 ms native NVML sampling. Zero prompts or PII stored. https://wattscaler.com</p></div></body></html>"""
    html_path.write_text(html, encoding="utf-8")
    return html_path, json_path


def run_phase_benchmark(
    gpu_idx: int,
    model: str,
    knee_mhz: int,
    prefill_knee_mhz: int | None,
    max_tokens: int,
    runs: int,
    upstream: str = "http://127.0.0.1:11434",
    write_report: bool = False,
) -> None:
    u_host, u_port, u_base = _parse_upstream(upstream)
    use_chat = "/inference/v1" in u_base or u_port != 11434
    with NVMLController(gpu_idx) as nvml:
        print(f"GPU {gpu_idx}: {nvml.get_name()} | Upstream: {upstream} (chat={use_chat})")
        try:
            t_l = nvml.lock_clock(knee_mhz, 210)
            t_u = nvml.unlock_clock()
            print(f"NVML lock_clock({knee_mhz})={t_l:.3f} ms | unlock_clock()={t_u:.3f} ms")
        except NVMLError as e:
            print(f"ERROR: NVML clock locking failed (run PowerShell as Administrator): {e}")
            return

        ctrl = PhaseController(nvml, knee_mhz=knee_mhz, prefill_knee_mhz=prefill_knee_mhz)
        srv = make_proxy_server(ctrl, "127.0.0.1", 11435, upstream_host=u_host, upstream_port=u_port)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()

        pf_lbl = f"{prefill_knee_mhz}" if prefill_knee_mhz else "Unlocked"
        try:
            print(f"Warming up {model} on {upstream} (untimed, cache-busted)...")
            _stream_completion(u_host, u_port, model, _build_rag_prompt(), 16, base_path=u_base, use_chat=use_chat)

            modes = [
                ("A. Stock (Unlocked)", u_host, u_port, "stock"),
                (f"B. Static Lock ({knee_mhz} MHz)", u_host, u_port, "static"),
                (f"C. WattScaler Dual-Knee ({pf_lbl}/{knee_mhz} MHz)", "127.0.0.1", 11435, "phase"),
            ]
            summary: list[dict[str, Any]] = []

            for label, host, port, kind in modes:
                if kind == "stock":
                    nvml.unlock_clock()
                elif kind == "static":
                    nvml.lock_clock(knee_mhz, 210)
                else:
                    nvml.unlock_clock()
                time.sleep(0.2)

                ttfts, dec_tps, watts_list, joules_list, tpw_list = [], [], [], [], []
                for r in range(runs):
                    prompt = _build_rag_prompt()
                    sampler = NVMLPowerSampler(nvml, interval_s=0.05)
                    sampler.start()
                    try:
                        m = _stream_completion(host, port, model, prompt, max_tokens, base_path=u_base, use_chat=use_chat)
                    finally:
                        avg_w = sampler.stop()
                    energy_j = avg_w * m["total_s"]
                    tpw = m["decode_tps"] / max(avg_w, 1e-6)
                    ttfts.append(m["ttft_ms"])
                    dec_tps.append(m["decode_tps"])
                    watts_list.append(avg_w)
                    joules_list.append(energy_j)
                    tpw_list.append(tpw)
                    print(
                        f"  [{label}] run {r+1}/{runs}: TTFT={m['ttft_ms']:.1f}ms, "
                        f"decode={m['decode_tps']:.1f} tok/s, avg={avg_w:.1f}W, E={energy_j:.1f}J"
                    )

                summary.append({
                    "label": label,
                    "ttft_ms": statistics.mean(ttfts),
                    "decode_tps": statistics.mean(dec_tps),
                    "watts": statistics.mean(watts_list),
                    "joules": statistics.mean(joules_list),
                    "tpw": statistics.mean(tpw_list),
                })
        finally:
            srv.shutdown()
            nvml.unlock_clock()

        base = summary[0]
        print(f"\n### 3-Way Long-Prompt RAG Benchmark ({model}, ~2.5k-tok cache-busted prompt, {max_tokens} out, 50ms NVML)")
        print("| Mode | TTFT (ms) | Decode tok/s | Avg Active Power (W) | Total Energy (J) | Tokens/Watt | TTFT vs Stock | Tok/W Gain |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for s in summary:
            ttft_pct = ((s["ttft_ms"] - base["ttft_ms"]) / max(base["ttft_ms"], 1e-6)) * 100.0
            tpw_pct = ((s["tpw"] - base["tpw"]) / max(base["tpw"], 1e-6)) * 100.0
            print(
                f"| **{s['label']}** | {s['ttft_ms']:.1f} | {s['decode_tps']:.2f} | "
                f"{s['watts']:.1f} W | {s['joules']:.1f} J | **{s['tpw']:.4f}** | "
                f"{ttft_pct:+.1f}% | **{tpw_pct:+.1f}%** |"
            )
        if write_report:
            hp, jp = _write_audit_report(
                nvml.get_name(),
                nvml.get_driver_version(),
                nvml.get_nvml_version(),
                model,
                len(_build_rag_prompt()),
                max_tokens,
                runs,
                summary,
            )
            print(f"\nAudit report written -> {hp} & {jp}")


def run_calibrate(gpu_idx: int, model: str, max_tokens: int = 128) -> dict[str, Any]:
    with NVMLController(gpu_idx) as nvml:
        name = nvml.get_name()
        max_clk = nvml.get_max_sm_clock_mhz()
        # Build 4-5 candidate clock points within the GPU's supported range
        candidates: list[int | None] = [None]
        for mhz in (1800, 1500, 1200, 900):
            if mhz < max_clk:
                candidates.append(mhz)
        print(f"Calibrating GPU {gpu_idx}: {name} (max SM={max_clk} MHz, model={model})")
        can_lock = True
        try:
            nvml.unlock_clock()
        except NVMLError as e:
            can_lock = False
            print(f"Note: NVML clock lock unavailable ({e}); running read-only calibration.")

        try:
            _stream_completion(UPSTREAM_HOST, UPSTREAM_PORT, model, _build_rag_prompt(), 16)
        except Exception as e:
            print(f"Warning: warmup failed ({e})")

        points: list[dict[str, Any]] = []
        try:
            for clk in candidates:
                if can_lock:
                    if clk is None:
                        nvml.unlock_clock()
                    else:
                        nvml.lock_clock(clk, 210)
                    time.sleep(0.2)
                sampler = NVMLPowerSampler(nvml, interval_s=0.05)
                sampler.start()
                try:
                    m = _stream_completion(UPSTREAM_HOST, UPSTREAM_PORT, model, _build_rag_prompt(), max_tokens)
                finally:
                    avg_w = sampler.stop()
                tpw = m["decode_tps"] / max(avg_w, 1e-6)
                lbl = f"{clk} MHz" if clk else "Stock"
                print(f"  [{lbl:>8}] decode={m['decode_tps']:.1f} tok/s | avg={avg_w:.1f} W | {tpw:.4f} tok/W")
                points.append({
                    "clock_mhz": clk,
                    "label": lbl,
                    "decode_tps": round(m["decode_tps"], 2),
                    "avg_watts": round(avg_w, 1),
                    "tpw": round(tpw, 4),
                })
                if not can_lock:
                    break
        finally:
            if can_lock:
                nvml.unlock_clock()

        locked_pts = [pt for pt in points if pt["clock_mhz"] is not None]
        best = max(locked_pts, key=lambda x: x["tpw"]) if locked_pts else points[0]
        knee = int(best["clock_mhz"] or 1500)
        profile = {
            "gpu": name,
            "gpu_index": gpu_idx,
            "max_sm_clock_mhz": max_clk,
            "model": model,
            "knee_mhz": knee,
            "best_tpw": best["tpw"],
            "best_watts": best["avg_watts"],
            "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "points": points,
        }
        PROFILE_PATH.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        print(f"Saved optimal efficiency knee ({knee} MHz, {best['tpw']} tok/W) -> {PROFILE_PATH}")
        return profile


def _load_saved_knee(default_knee: int) -> int:
    if PROFILE_PATH.exists():
        try:
            data = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
            if data.get("knee_mhz"):
                return int(data["knee_mhz"])
        except Exception:
            pass
    return default_knee


def run_concurrent_stress(
    gpu_idx: int,
    model: str,
    knee_mhz: int,
    prefill_knee_mhz: int | None = 2250,
    max_tokens: int = 256,
    users: int = 4,
    stagger_s: float = 0.4,
) -> None:
    import concurrent.futures
    import math

    def p95(vals: list[float]) -> float:
        s = sorted(vals)
        return s[min(len(s) - 1, max(0, int(math.ceil(0.95 * len(s))) - 1))]

    pf_lbl = f"{prefill_knee_mhz}" if prefill_knee_mhz else "Unlocked"
    with NVMLController(gpu_idx) as nvml:
        print(f"GPU {gpu_idx}: {nvml.get_name()} | 4-User Staggered RAG Stress ({model}, dual-knee={pf_lbl}/{knee_mhz} MHz)")
        ctrl = PhaseController(nvml, knee_mhz=knee_mhz, prefill_knee_mhz=prefill_knee_mhz)
        srv = make_proxy_server(ctrl, "127.0.0.1", 11435)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        try:
            print(f"Warming up {model} (untimed, cache-busted)...")
            _stream_completion(UPSTREAM_HOST, UPSTREAM_PORT, model, _build_rag_prompt(), 16)

            modes = [
                ("A. Stock (Unlocked)", UPSTREAM_HOST, UPSTREAM_PORT, "stock"),
                (f"B. Static Lock ({knee_mhz} MHz)", UPSTREAM_HOST, UPSTREAM_PORT, "static"),
                (f"C. WattScaler Dual-Knee ({pf_lbl}/{knee_mhz} MHz)", "127.0.0.1", 11435, "phase"),
            ]
            summary: list[dict[str, Any]] = []

            for label, host, port, kind in modes:
                if kind == "static":
                    nvml.lock_clock(knee_mhz, 210)
                else:
                    nvml.unlock_clock()
                ctrl.phase_switches = 0
                ctrl.peak_prefill_inflight = 0
                time.sleep(0.3)

                def _worker(idx: int) -> dict[str, float]:
                    time.sleep(idx * stagger_s)
                    return _stream_completion(host, port, model, _build_rag_prompt(), max_tokens)

                sampler = NVMLPowerSampler(nvml, interval_s=0.05)
                sampler.start()
                t0 = time.perf_counter()
                try:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=users) as pool:
                        results = [f.result() for f in [pool.submit(_worker, i) for i in range(users)]]
                finally:
                    wall_s = max(time.perf_counter() - t0, 1e-6)
                    avg_w = sampler.stop()

                ttfts = [r["ttft_ms"] for r in results]
                total_toks = sum(r["tokens"] for r in results)
                agg_tps = total_toks / wall_s
                energy_j = avg_w * wall_s
                tpw = agg_tps / max(avg_w, 1e-6)
                ttft_str = ", ".join(f"{x:.0f}ms" for x in ttfts)
                print(
                    f"  [{label}] TTFTs=[{ttft_str}] | P95={p95(ttfts):.0f}ms | "
                    f"agg={agg_tps:.1f} tok/s | avg={avg_w:.1f}W | E={energy_j:.0f}J"
                )
                if kind == "phase":
                    print(
                        f"    -> Phase switches: {ctrl.phase_switches} | "
                        f"Peak prefill_inflight: {ctrl.peak_prefill_inflight} | Final phase: {ctrl.phase}"
                    )
                summary.append({
                    "label": label,
                    "p95_ttft_ms": p95(ttfts),
                    "avg_ttft_ms": statistics.mean(ttfts),
                    "agg_tps": agg_tps,
                    "watts": avg_w,
                    "joules": energy_j,
                    "tpw": tpw,
                })
        finally:
            srv.shutdown()
            nvml.unlock_clock()

        base = summary[0]
        print(f"\n### 4-User Staggered Concurrent RAG Stress ({model}, 400ms stagger, ~2.5k-tok prompts, 50ms NVML)")
        print("| Mode | Avg TTFT (ms) | P95 TTFT (ms) | Agg tok/s | Avg Active Power (W) | Total Energy (J) | Tokens/Watt | P95 TTFT vs Stock | Tok/W Gain |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in summary:
            ttft_pct = ((s["p95_ttft_ms"] - base["p95_ttft_ms"]) / max(base["p95_ttft_ms"], 1e-6)) * 100.0
            tpw_pct = ((s["tpw"] - base["tpw"]) / max(base["tpw"], 1e-6)) * 100.0
            print(
                f"| **{s['label']}** | {s['avg_ttft_ms']:.1f} | {s['p95_ttft_ms']:.1f} | "
                f"{s['agg_tps']:.2f} | {s['watts']:.1f} W | {s['joules']:.1f} J | "
                f"**{s['tpw']:.4f}** | {ttft_pct:+.1f}% | **{tpw_pct:+.1f}%** |"
            )


def _load_saved_knees(default_decode: int = 1500, default_prefill: int = 2250) -> tuple[int, int]:
    if PROFILE_PATH.exists():
        try:
            data = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
            dec = int(data.get("decode_knee_mhz") or data.get("knee_mhz") or default_decode)
            pre = int(data.get("prefill_knee_mhz") or default_prefill)
            return dec, pre
        except Exception:
            pass
    return default_decode, default_prefill


def main() -> None:
    p = argparse.ArgumentParser(description="WattScaler 3-State Dual-Knee NVML Streaming Proxy")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--port", type=int, default=11435)
    p.add_argument("--upstream", type=str, default="http://127.0.0.1:11434", help="Upstream backend URL (Ollama, vLLM, or Magnitude)")
    p.add_argument("--knee", type=int, default=None, help="Decode core-clock lock MHz")
    p.add_argument("--prefill-knee", type=int, default=None, help="Prefill core-clock lock MHz")
    p.add_argument("--max-temp", type=int, default=78, help="Thermal watchdog threshold in Celsius")
    p.add_argument("--calibrate", action="store_true", help="Auto-calibrate decode knee and save wattscaler_profile.json")
    p.add_argument("--sweep-prefill", action="store_true", help="Sweep prefill clocks to discover prefill_knee_mhz")
    p.add_argument("--phase-bench", action="store_true", help="Run 3-way A/B/C RAG benchmark")
    p.add_argument("--report", action="store_true", help="Write self-verifying HTML + JSON audit report after --phase-bench")
    p.add_argument("--concurrent-stress", action="store_true", help="Run 4-user staggered concurrent RAG stress test")
    p.add_argument("--model", type=str, default="llama3.1:8b")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--runs", type=int, default=3)
    args = p.parse_args()

    u_host, u_port, _ = _parse_upstream(args.upstream)
    _enforce_community_edition(args.gpu, u_host)

    if args.calibrate:
        run_calibrate(args.gpu, args.model, max_tokens=min(args.max_tokens, 128))
        return

    saved_dec, saved_pre = _load_saved_knees(1500, 2250)
    knee = args.knee if args.knee is not None else saved_dec
    prefill_knee = args.prefill_knee if args.prefill_knee is not None else saved_pre

    if args.sweep_prefill:
        run_sweep_prefill(args.gpu, args.model, decode_knee_mhz=knee)
        return

    if args.phase_bench:
        run_phase_benchmark(
            args.gpu, args.model, knee, prefill_knee, args.max_tokens, args.runs,
            upstream=args.upstream, write_report=args.report,
        )
        return

    if args.concurrent_stress:
        run_concurrent_stress(args.gpu, args.model, knee, prefill_knee, args.max_tokens)
        return

    with NVMLController(args.gpu) as nvml:
        ctrl = PhaseController(nvml, knee_mhz=knee, prefill_knee_mhz=prefill_knee)
        watchdog = ThermalWatchdog(ctrl, max_temp_c=args.max_temp, interval_s=2.0)
        watchdog.start()
        srv = make_proxy_server(ctrl, "127.0.0.1", args.port, upstream_host=u_host, upstream_port=u_port)
        print(
            f"WattScaler Dual-Knee Proxy listening on http://127.0.0.1:{args.port} -> {args.upstream} "
            f"(prefill={prefill_knee} MHz, decode={knee} MHz, max_temp={args.max_temp}C)"
        )
        print(f"Live stats: http://127.0.0.1:{args.port}/wattscaler/stats | Prometheus: http://127.0.0.1:{args.port}/metrics")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            watchdog.stop()
            srv.server_close()


if __name__ == "__main__":
    main()
