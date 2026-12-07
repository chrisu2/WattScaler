"""WattScaler Single-File Portable App (Windows + Linux, Zero Dependencies).

Usage on Windows (Run PowerShell as Administrator to allow GPU power/clock control):
  python wattscaler.py                                      # Live NVIDIA GPU web console
  python wattscaler.py --sweep --model llama3.1:8b          # Auto-sweep core-clock efficiency knee
  python wattscaler.py --sweep --model llama3.1:8b --update-one-pager
  python wattscaler.py --simulate                           # Test mode without GPU
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import statistics
import subprocess
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROMPT = (
    "Explain in clear technical detail how on-premise AI appliances reduce cloud egress costs, "
    "meet HIPAA and warehouse data-residency requirements, and stay within 15A circuit limits "
    "using GPU power capping and core-clock locking."
)


def _float(val: str, default: float = 0.0) -> float:
    try:
        return float(val.strip())
    except Exception:
        return default


class GPU:
    def __init__(self, idx: int = 0, simulate: bool = False) -> None:
        self.idx = idx
        self.simulate = simulate
        self.sim_pl = 220.0
        self.sim_clk: int | None = None

    def _run_smi(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        cmd = ["nvidia-smi", f"-i", str(self.idx)] + args
        if os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() != 0:
            cmd = ["sudo", "-n"] + cmd
        return subprocess.run(cmd, capture_output=True, text=True)

    def read_power_w(self) -> float:
        if self.simulate:
            clk_scale = (self.sim_clk / 2400.0) ** 1.4 if self.sim_clk else 1.0
            return round(min(self.sim_pl, 250.0 * clk_scale), 2)
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={self.idx}", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.STDOUT,
        ).strip().splitlines()[0]
        return _float(out, 0.0)

    def read(self) -> dict[str, Any]:
        if self.simulate:
            draw = self.read_power_w()
            return {
                "name": "Simulated NVIDIA RTX 5070", "simulate": True,
                "driver_version": "570.00-sim",
                "power_w": round(draw, 1), "limit_w": self.sim_pl,
                "min_w": 175.0, "max_w": 300.0, "default_w": 250.0,
                "temp_c": round(32.0 + (draw / 250.0) * 38.0, 1),
                "util_pct": 88.0, "mem_used_mb": 5200.0, "mem_total_mb": 12227.0,
                "clock_mhz": self.sim_clk or 2520, "clock_lock_mhz": self.sim_clk,
            }
        fields = (
            "name,power.draw,power.limit,power.min_limit,power.max_limit,"
            "power.default_limit,temperature.gpu,utilization.gpu,memory.used,memory.total,clocks.gr,driver_version"
        )
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={self.idx}", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.STDOUT,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0], "simulate": False,
            "driver_version": parts[11] if len(parts) > 11 else "unknown",
            "power_w": _float(parts[1]), "limit_w": _float(parts[2], 250.0),
            "min_w": _float(parts[3], 175.0), "max_w": _float(parts[4], 300.0),
            "default_w": _float(parts[5], _float(parts[4], 250.0)),
            "temp_c": _float(parts[6]), "util_pct": _float(parts[7]),
            "mem_used_mb": _float(parts[8]), "mem_total_mb": _float(parts[9]),
            "clock_mhz": int(round(_float(parts[10], 0.0))),
            "clock_lock_mhz": self.sim_clk,
        }

    def set_limit(self, watts: float) -> tuple[bool, str]:
        if self.simulate:
            self.sim_pl = round(watts, 1)
            return True, f"Simulated cap set to {self.sim_pl}W"
        p = self._run_smi(["-pl", str(int(round(watts)))])
        if p.returncode == 0:
            return True, f"GPU power limit set to {int(round(watts))}W"
        msg = (p.stderr or p.stdout or "Failed").strip()
        return False, f"Power cap error (run PowerShell as Admin?): {msg}"

    def set_clock_lock(self, mhz: int | None) -> tuple[bool, str]:
        if self.simulate:
            self.sim_clk = mhz if (mhz and mhz > 0) else None
            return True, f"Simulated clock {'locked to ' + str(self.sim_clk) + ' MHz' if self.sim_clk else 'unlocked'}"
        if not mhz or mhz <= 0:
            p = self._run_smi(["-rgc"])
            if p.returncode == 0:
                self.sim_clk = None
                return True, "GPU core clock unlocked (-rgc)"
            msg = (p.stderr or p.stdout or "Failed").strip()
            return False, f"Clock reset error (run PowerShell as Admin?): {msg}"
        p = self._run_smi(["-lgc", f"210,{int(mhz)}"])
        if p.returncode == 0:
            self.sim_clk = int(mhz)
            return True, f"GPU core clock locked to 210-{int(mhz)} MHz"
        msg = (p.stderr or p.stdout or "Failed").strip()
        return False, f"Clock lock error (run PowerShell as Admin?): {msg}"


class PowerSampler:
    """Background thread polling nvidia-smi every 100ms strictly during active inference."""

    def __init__(self, gpu: GPU, interval_s: float = 0.1) -> None:
        self.gpu = gpu
        self.interval_s = interval_s
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                w = self.gpu.read_power_w()
                if w > 0:
                    self.samples.append(w)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> float:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if not self.samples:
            return max(self.gpu.read_power_w(), 1.0)
        return max(statistics.mean(self.samples), 1.0)


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, int(math.ceil(0.95 * len(s))) - 1))], 1)


def _live_req(endpoint: str, model: str, max_tokens: int) -> tuple[int, float]:
    body = json.dumps({"model": model, "prompt": PROMPT, "max_tokens": max_tokens, "temperature": 0.2}).encode()
    req = urllib.request.Request(endpoint, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    ms = (time.perf_counter() - t0) * 1000.0
    toks = int((data.get("usage") or {}).get("completion_tokens") or max_tokens)
    return toks, ms


def measure_point(
    gpu: GPU,
    target_w: float,
    clock_mhz: int | None,
    endpoint: str,
    model: str,
    batch: int,
    max_tokens: int = 256,
    steps: int = 2,
) -> dict[str, Any]:
    pl_ok, pl_note = gpu.set_limit(target_w)
    clk_ok, clk_note = gpu.set_clock_lock(clock_mhz)
    time.sleep(0.4 if not gpu.simulate else 0.05)

    live = bool(endpoint)
    tps_list, w_list, lats, sample_counts = [], [], [], []

    for _ in range(steps):
        sampler = PowerSampler(gpu, interval_s=0.1)
        if live:
            sampler.start()
            t0 = time.perf_counter()
            toks = 0
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as pool:
                    futs = [pool.submit(_live_req, endpoint, model, max_tokens) for _ in range(batch)]
                    for t, ms in [f.result() for f in futs]:
                        toks += t
                        lats.append(ms)
            finally:
                avg_step_w = sampler.stop()
            elapsed = max(time.perf_counter() - t0, 1e-6)
            tps = toks / elapsed
            sample_counts.append(len(sampler.samples))
        else:
            avg_step_w = max(gpu.read_power_w(), 1.0)
            clk_ratio = (clock_mhz / 2400.0) if clock_mhz else 1.0
            tps = 95.0 * (clk_ratio ** 0.55) * (1.0 + 0.12 * math.log2(max(1, batch)))
            lats.extend([(1000.0 / tps) * max_tokens * 0.2] * batch)
            sample_counts.append(10)
        tps_list.append(tps)
        w_list.append(avg_step_w)

    avg_tps = statistics.mean(tps_list)
    avg_w = statistics.mean(w_list)
    tpw = avg_tps / max(avg_w, 1e-6)
    jpt = avg_w / max(avg_tps, 1e-6)
    return {
        "label": f"{clock_mhz} MHz" if clock_mhz else "Stock (Unlocked)",
        "power_cap_w": round(target_w, 1),
        "clock_mhz": clock_mhz,
        "batch": batch,
        "tps": round(avg_tps, 2),
        "watts": round(avg_w, 1),
        "tpw": round(tpw, 4),
        "jpt": round(jpt, 3),
        "p95_ms": _p95(lats),
        "samples": int(sum(sample_counts)),
        "cap_ok": pl_ok and clk_ok,
        "note": f"{pl_note} | {clk_note}",
    }


def run_ab(
    gpu: GPU,
    power_cap: float,
    clock_mhz: int | None,
    endpoint: str,
    model: str,
    batch: int,
    max_tokens: int = 256,
    steps: int = 2,
) -> dict[str, Any]:
    info = gpu.read()
    stock_w = info["default_w"] or info["max_w"] or 250.0
    # Equal concurrency for apples-to-apples comparison
    base = measure_point(gpu, stock_w, None, endpoint, model, batch, max_tokens=max_tokens, steps=steps)
    opt = measure_point(gpu, power_cap, clock_mhz, endpoint, model, batch, max_tokens=max_tokens, steps=steps)
    return {
        "mode": f"LIVE ({model}, batch={batch}, max_tokens={max_tokens})" if endpoint else "SIMULATED LOAD",
        "gpu": info["name"],
        "baseline": base,
        "wattscaler": opt,
        "tpw_gain_pct": round(((opt["tpw"] - base["tpw"]) / max(base["tpw"], 1e-6)) * 100, 1),
        "power_save_pct": round(((base["watts"] - opt["watts"]) / max(base["watts"], 1e-6)) * 100, 1),
        "jpt_save_pct": round(((base["jpt"] - opt["jpt"]) / max(base["jpt"], 1e-6)) * 100, 1),
    }


def run_sweep(
    gpu: GPU,
    endpoint: str,
    model: str,
    batch: int = 4,
    max_tokens: int = 256,
    steps: int = 2,
    clocks: list[int | None] | None = None,
) -> dict[str, Any]:
    info = gpu.read()
    stock_w = info["default_w"] or info["max_w"] or 250.0
    points = clocks if clocks is not None else [None, 1800, 1500, 1200, 900]
    results: list[dict[str, Any]] = []
    try:
        # Warmup 1 request if live so model is resident in VRAM
        if endpoint:
            try:
                _live_req(endpoint, model, 16)
            except Exception:
                pass
        for clk in points:
            res = measure_point(gpu, stock_w, clk, endpoint, model, batch, max_tokens=max_tokens, steps=steps)
            results.append(res)
    finally:
        gpu.set_clock_lock(None)
        gpu.set_limit(stock_w)

    base = results[0]
    for r in results:
        r["tpw_gain_pct"] = round(((r["tpw"] - base["tpw"]) / max(base["tpw"], 1e-6)) * 100, 1)
        r["power_save_pct"] = round(((base["watts"] - r["watts"]) / max(base["watts"], 1e-6)) * 100, 1)
        r["jpt_save_pct"] = round(((base["jpt"] - r["jpt"]) / max(base["jpt"], 1e-6)) * 100, 1)

    best = max(results, key=lambda x: x["tpw"])
    return {
        "gpu": info["name"],
        "model": model,
        "batch": batch,
        "max_tokens": max_tokens,
        "results": results,
        "best": best,
    }


def format_sweep_markdown(sweep: dict[str, Any]) -> str:
    lines = [
        f"### Core-Clock Efficiency Sweep (`{sweep['model']}`, Batch {sweep['batch']}, `max_tokens={sweep['max_tokens']}`, 100 ms Active Power Sampling)",
        "",
        "| Profile | Throughput (tok/s) | Avg Active Power (W) | Tokens / Watt | Joules / Token | P95 Latency (ms) | Tok/W Gain | Power Saved |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sweep["results"]:
        gain = f"{r['tpw_gain_pct']:+.1f}%"
        psave = f"{r['power_save_pct']:+.1f}%"
        star = " ⭐" if r["label"] == sweep["best"]["label"] else ""
        lines.append(
            f"| **{r['label']}**{star} | {r['tps']:.2f} | {r['watts']:.1f} W | **{r['tpw']:.4f}** | "
            f"{r['jpt']:.3f} J/tok | {r['p95_ms']:.1f} | {gain} | {psave} |"
        )
    best = sweep["best"]
    lines.append("")
    lines.append(
        f"**Efficiency Knee:** **{best['label']}** achieved **{best['tpw']:.4f} tok/W** "
        f"({best['tpw_gain_pct']:+.1f}% vs. Stock) at **{best['watts']:.1f} W** "
        f"({best['power_save_pct']:+.1f}% power saved, **{best['jpt']:.3f} J/tok**)."
    )
    return "\n".join(lines)


HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>WattScaler Console</title>
<style>
body{font-family:Segoe UI,sans-serif;background:#0b0f17;color:#e6edf7;margin:0;padding:20px}
.wrap{max-width:1100px;margin:auto}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:14px 0}
.two{display:grid;grid-template-columns:1.05fr 1.15fr;gap:14px}@media(max-width:850px){.two{grid-template-columns:1fr}}
.card{background:#121826;border:1px solid #253047;border-radius:12px;padding:15px}
.k{font-size:12px;color:#8fa3bf;text-transform:uppercase}.v{font-size:26px;font-weight:700;margin-top:4px}.s{font-size:12px;color:#22c55e;margin-top:4px}
button{background:#182133;color:#e6edf7;border:1px solid #253047;padding:6px 10px;border-radius:8px;cursor:pointer;margin:0 6px 8px 0;font-size:12px}
button.pri{background:#38bdf8;color:#06131f;border:none;font-weight:700}
button.acc{background:#22c55e;color:#052010;border:none;font-weight:700}
input[type=range]{width:100%;accent-color:#38bdf8}input[type=text]{width:100%;background:#182133;color:#e6edf7;border:1px solid #253047;padding:8px;border-radius:8px;margin:5px 0;box-sizing:border-box}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:7px;border-bottom:1px solid #253047;text-align:left}th{color:#8fa3bf}
.g{color:#22c55e;font-weight:700}#msg{font-size:12px;color:#f59e0b;margin-top:8px}
</style></head><body><div class="wrap">
<h2 style="margin:0">Watt<span style="color:#38bdf8">Scaler</span> — On-Premise AI & Tokens-per-Watt Console</h2>
<div id="gpu-name" style="color:#8fa3bf;font-size:13px;margin-top:4px">Detecting GPU...</div>
<div class="grid">
  <div class="card"><div class="k">Live Power</div><div class="v" id="pw">-- W</div><div class="s" id="pl">Cap: -- W</div></div>
  <div class="card"><div class="k">Core Clock / Temp</div><div class="v" id="clk">-- MHz</div><div class="s" id="tmp">-- °C · Util: --%</div></div>
  <div class="card"><div class="k">VRAM Used</div><div class="v" id="mem">-- GB</div><div class="s" id="memt">Total: -- GB</div></div>
  <div class="card"><div class="k">Tokens / Watt</div><div class="v" id="tpw">--</div><div class="s" id="gain">Run benchmark</div></div>
</div>
<div class="two">
  <div class="card"><h3 style="margin-top:0">Power & Core-Clock Controls</h3>
    <div style="font-size:12px;color:#8fa3bf;margin-bottom:4px">Power-Cap Profiles (-pl)</div>
    <div>
      <button onclick="preset(0.55)">Hospital Silent (55%)</button>
      <button onclick="preset(0.68)">Warehouse 15A (68%)</button>
      <button onclick="preset(0.82)">Rack Dense (82%)</button>
      <button onclick="preset(1.0)">Stock (100%)</button>
    </div>
    <label>Power Cap: <b id="pl-lbl">250 W</b></label>
    <input id="pl-s" type="range" min="100" max="350" value="250" oninput="plLbl()" onchange="applyCap()">

    <div style="font-size:12px;color:#8fa3bf;margin:8px 0 4px">Core-Clock Lock (-lgc, bypasses -pl floor)</div>
    <div>
      <button onclick="setClk(900)">900 MHz</button>
      <button onclick="setClk(1200)">1200 MHz</button>
      <button onclick="setClk(1500)">1500 MHz</button>
      <button onclick="setClk(1800)">1800 MHz</button>
      <button onclick="setClk(0)">Unlocked</button>
    </div>
    <label>Core Clock Cap: <b id="clk-lbl">Unlocked</b></label>
    <input id="clk-s" type="range" min="0" max="2400" step="50" value="0" oninput="clkLbl()" onchange="applyClk()">

    <label>Concurrency (Equal Batch): <b id="b-lbl">4</b></label>
    <input id="b-s" type="range" min="1" max="12" value="4" oninput="document.getElementById('b-lbl').textContent=this.value">
    <input id="ep" type="text" value="http://localhost:11434/v1/completions" placeholder="Leave blank for simulated load">
    <input id="mdl" type="text" value="llama3.1:8b" placeholder="Ollama model (e.g. llama3.1:8b or llama3.2:3b)">
    <button class="pri" onclick="bench(true)">Run LIVE A/B (100ms Sampler)</button>
    <button class="acc" onclick="runSweep()">Auto-Sweep Efficiency Knee</button>
    <button onclick="bench(false)">Simulated A/B</button>
    <button onclick="exportTelemetry()">Export Zero-PII Hardware Profile</button>
    <div id="msg">Ready.</div>
  </div>
  <div class="card"><h3 style="margin-top:0">A/B Proof (Equal Concurrency)</h3>
    <table><thead><tr><th>Metric</th><th>Stock</th><th>WattScaler</th><th>Delta</th></tr></thead>
    <tbody>
      <tr><td>Tokens/Watt</td><td id="btpw">--</td><td id="wtpw">--</td><td class="g" id="dtpw">--</td></tr>
      <tr><td>Joules/Token</td><td id="bjpt">--</td><td id="wjpt">--</td><td class="g" id="djpt">--</td></tr>
      <tr><td>Avg Active Power</td><td id="bw">--</td><td id="ww">--</td><td class="g" id="dw">--</td></tr>
      <tr><td>Throughput</td><td id="btps">--</td><td id="wtps">--</td><td id="dtps">--</td></tr>
      <tr><td>P95 Latency</td><td id="blat">--</td><td id="wlat">--</td><td id="dlat">--</td></tr>
    </tbody></table>
    <div id="bmode" style="font-size:12px;color:#8fa3bf;margin-top:10px"></div>
    <div id="sweep-box" style="margin-top:14px;display:none">
      <h4 style="margin:6px 0">Core-Clock Efficiency Sweep</h4>
      <table id="sweep-tbl"><thead><tr><th>Profile</th><th>tok/s</th><th>Watts</th><th>tok/W</th><th>J/tok</th><th>Gain</th></tr></thead><tbody></tbody></table>
    </div>
  </div>
</div>
<div class="card" style="margin-top:14px">
  <h3 style="margin-top:0">Fleet &amp; Facility ROI Calculator (Live $/Heat/Circuit Impact)</h3>
  <div style="display:flex;flex-wrap:wrap;gap:14px;align-items:end;margin-bottom:12px">
    <div>
      <label style="font-size:12px;color:#8fa3bf;display:block">GPU Count</label>
      <input id="roi-gpus" type="text" value="1" style="width:70px;display:inline-block" oninput="calcROI()">
      <button onclick="setGpus(1)">1</button><button onclick="setGpus(8)">8</button><button onclick="setGpus(64)">64</button><button onclick="setGpus(500)">500</button>
    </div>
    <div>
      <label style="font-size:12px;color:#8fa3bf;display:block">Electricity ($/kWh)</label>
      <input id="roi-rate" type="text" value="0.16" style="width:80px" oninput="calcROI()">
    </div>
    <div>
      <label style="font-size:12px;color:#8fa3bf;display:block">Cooling PUE</label>
      <select id="roi-pue" onchange="calcROI()" style="background:#182133;color:#e6edf7;border:1px solid #253047;padding:8px;border-radius:8px;margin:5px 0">
        <option value="1.0">1.0 (Office / Edge)</option>
        <option value="1.4" selected>1.4 (Datacenter)</option>
      </select>
    </div>
  </div>
  <div class="grid" style="margin:0">
    <div class="card"><div class="k">Annual $ Saved</div><div class="v g" id="roi-usd">$--</div><div class="s" id="roi-wsaved">Based on 79W saved/GPU</div></div>
    <div class="card"><div class="k">Heat Avoided</div><div class="v" id="roi-btu">-- BTU/hr</div><div class="s">watts_saved × 3.412</div></div>
    <div class="card"><div class="k">GPUs / 15A Circuit (GPU-only)</div><div class="v" id="roi-circ">-- vs --</div><div class="s">1,440W safe continuous load</div></div>
    <div class="card"><div class="k">Circuits / Capex Saved</div><div class="v g" id="roi-capex">--</div><div class="s">Est. $1,200/dedicated 15A drop</div></div>
  </div>
</div></div>
<script>
let maxW=300, minW=175, defW=250, init=false, roiBaseW=210.7, roiOptW=131.8;
function setGpus(n){document.getElementById('roi-gpus').value=n; calcROI();}
function calcROI(){
  const gpus=Math.max(1,parseFloat(document.getElementById('roi-gpus').value)||1);
  const rate=Math.max(0.01,parseFloat(document.getElementById('roi-rate').value)||0.16);
  const pue=parseFloat(document.getElementById('roi-pue').value)||1.0;
  const savedPerGpu=Math.max(1, roiBaseW-roiOptW);
  const totalSavedW=savedPerGpu*gpus;
  const annualUsd=(totalSavedW/1000.0)*24*365*rate*pue;
  const btuHr=totalSavedW*3.412;
  const stockPer15A=Math.max(1,Math.floor(1440/Math.max(roiBaseW,1)));
  const wwPer15A=Math.max(1,Math.floor(1440/Math.max(roiOptW,1)));
  const stockCircuits=Math.ceil(gpus/stockPer15A);
  const wwCircuits=Math.ceil(gpus/wwPer15A);
  const circSaved=Math.max(0, stockCircuits-wwCircuits);
  document.getElementById('roi-usd').textContent='$'+Math.round(annualUsd).toLocaleString()+'/yr';
  document.getElementById('roi-wsaved').textContent=savedPerGpu.toFixed(1)+'W saved/GPU ('+roiBaseW.toFixed(0)+'W→'+roiOptW.toFixed(0)+'W)';
  document.getElementById('roi-btu').textContent=Math.round(btuHr).toLocaleString()+' BTU/hr';
  document.getElementById('roi-circ').textContent=wwPer15A+' vs '+stockPer15A;
  document.getElementById('roi-capex').textContent=circSaved+' drops ($'+(circSaved*1200).toLocaleString()+')';
}
function plLbl(){document.getElementById('pl-lbl').textContent=document.getElementById('pl-s').value+' W'}
function clkLbl(){const v=parseInt(document.getElementById('clk-s').value,10);document.getElementById('clk-lbl').textContent=v>0?(v+' MHz'):'Unlocked'}
function fmtPct(v){return (v>=0?'+':'')+v+'%'}
async function poll(){
  const d=await (await fetch('/api/telemetry')).json();
  document.getElementById('gpu-name').textContent=d.name+(d.simulate?' [SIMULATE]':' [LIVE NVIDIA]');
  document.getElementById('pw').textContent=d.power_w+' W';
  document.getElementById('pl').textContent='Cap: '+d.limit_w+' W (Range '+d.min_w+'-'+d.max_w+'W)';
  document.getElementById('clk').textContent=(d.clock_mhz||0)+' MHz';
  document.getElementById('tmp').textContent=d.temp_c+' °C · Util: '+d.util_pct+'%';
  document.getElementById('mem').textContent=(d.mem_used_mb/1024).toFixed(1)+' GB';
  document.getElementById('memt').textContent='Total: '+(d.mem_total_mb/1024).toFixed(1)+' GB';
  if(!init){
    minW=Math.max(50,d.min_w); maxW=Math.max(minW+10,d.max_w); defW=d.default_w||maxW;
    const s=document.getElementById('pl-s'); s.min=minW; s.max=maxW; s.value=Math.round(d.limit_w);
    plLbl(); clkLbl(); init=true;
  }
}
async function applyCap(){
  const w=parseFloat(document.getElementById('pl-s').value);
  const r=await (await fetch('/api/apply',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({power_cap_w:w})})).json();
  document.getElementById('msg').textContent=r.message; poll();
}
async function applyClk(){
  const mhz=parseInt(document.getElementById('clk-s').value,10);
  const r=await (await fetch('/api/clock',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({clock_mhz:mhz})})).json();
  document.getElementById('msg').textContent=r.message; poll();
}
function preset(pct){
  const w=Math.max(minW,Math.min(maxW,Math.round(defW*pct)));
  document.getElementById('pl-s').value=w; plLbl(); applyCap();
}
function setClk(mhz){document.getElementById('clk-s').value=mhz; clkLbl(); applyClk();}
async function bench(useLive){
  document.getElementById('msg').textContent=useLive?'Running LIVE A/B with 100ms active power sampling...':'Running simulated A/B...';
  const body={
    power_cap_w:parseFloat(document.getElementById('pl-s').value),
    clock_mhz:parseInt(document.getElementById('clk-s').value,10)||null,
    batch:parseInt(document.getElementById('b-s').value,10),
    endpoint:useLive?document.getElementById('ep').value.trim():'',
    model:document.getElementById('mdl').value.trim()
  };
  const r=await (await fetch('/api/benchmark',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
  if(r.error){document.getElementById('msg').textContent='Error: '+r.error;return;}
  document.getElementById('btpw').textContent=r.baseline.tpw; document.getElementById('wtpw').textContent=r.wattscaler.tpw;
  document.getElementById('dtpw').textContent=fmtPct(r.tpw_gain_pct);
  document.getElementById('bjpt').textContent=r.baseline.jpt+' J'; document.getElementById('wjpt').textContent=r.wattscaler.jpt+' J';
  document.getElementById('djpt').textContent=fmtPct(-r.jpt_save_pct);
  document.getElementById('bw').textContent=r.baseline.watts+' W'; document.getElementById('ww').textContent=r.wattscaler.watts+' W';
  document.getElementById('dw').textContent=fmtPct(-r.power_save_pct);
  document.getElementById('btps').textContent=r.baseline.tps+' tok/s'; document.getElementById('wtps').textContent=r.wattscaler.tps+' tok/s';
  document.getElementById('dtps').textContent=(r.wattscaler.tps-r.baseline.tps).toFixed(1)+' tok/s';
  document.getElementById('blat').textContent=r.baseline.p95_ms+' ms'; document.getElementById('wlat').textContent=r.wattscaler.p95_ms+' ms';
  document.getElementById('dlat').textContent=(r.wattscaler.p95_ms-r.baseline.p95_ms).toFixed(1)+' ms';
  document.getElementById('tpw').textContent=r.wattscaler.tpw; document.getElementById('gain').textContent=fmtPct(r.tpw_gain_pct)+' vs stock';
  document.getElementById('bmode').textContent=r.mode+' · '+r.wattscaler.note;
  if(r.baseline.watts>r.wattscaler.watts){roiBaseW=r.baseline.watts; roiOptW=r.wattscaler.watts; calcROI();}
  document.getElementById('msg').textContent='Benchmark complete!'; poll();
}
async function runSweep(){
  document.getElementById('msg').textContent='Running 5-point Core-Clock Sweep (Stock, 1800, 1500, 1200, 900 MHz)...';
  const body={
    batch:parseInt(document.getElementById('b-s').value,10),
    endpoint:document.getElementById('ep').value.trim(),
    model:document.getElementById('mdl').value.trim()
  };
  const r=await (await fetch('/api/sweep',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
  if(r.error){document.getElementById('msg').textContent='Error: '+r.error;return;}
  const tb=document.querySelector('#sweep-tbl tbody'); tb.innerHTML='';
  for(const x of r.results){
    const tr=document.createElement('tr');
    const star=x.label===r.best.label?' ⭐':'';
    tr.innerHTML=`<td>${x.label}${star}</td><td>${x.tps}</td><td>${x.watts} W</td><td class="g">${x.tpw}</td><td>${x.jpt}</td><td class="g">${fmtPct(x.tpw_gain_pct)}</td>`;
    tb.appendChild(tr);
  }
  document.getElementById('sweep-box').style.display='block';
  document.getElementById('msg').textContent='Sweep complete! Best: '+r.best.label+' ('+r.best.tpw+' tok/W, '+fmtPct(r.best.tpw_gain_pct)+')';
  poll();
}
async function exportTelemetry(){
  const r=await (await fetch('/api/export-telemetry',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'})).json();
  document.getElementById('msg').textContent=r.ok?('Exported Zero-PII profile -> '+r.path):('Export error: '+r.error);
}
poll(); calcROI(); setInterval(poll,2000);
</script></body></html>"""


def update_one_pager(one_pager_path: Path, sweep: dict[str, Any]) -> None:
    md_block = format_sweep_markdown(sweep)
    marker_start = "<!-- SWEEP_RESULTS_START -->"
    marker_end = "<!-- SWEEP_RESULTS_END -->"
    wrapped = f"{marker_start}\n{md_block}\n{marker_end}"
    if one_pager_path.exists():
        text = one_pager_path.read_text(encoding="utf-8")
        if marker_start in text and marker_end in text:
            pre = text.split(marker_start)[0]
            post = text.split(marker_end)[1]
            one_pager_path.write_text(pre + wrapped + post, encoding="utf-8")
            return
        one_pager_path.write_text(text.rstrip() + "\n\n" + wrapped + "\n", encoding="utf-8")
    else:
        one_pager_path.write_text("# WattScaler Benchmark\n\n" + wrapped + "\n", encoding="utf-8")


def export_zero_pii_telemetry(
    gpu: GPU, last_ab: dict[str, Any] | None = None, out_path: Path | None = None
) -> Path:
    """Export strictly hardware-only, zero-PII silicon telemetry for Founding Partner review."""
    info = gpu.read()
    base_dir = Path(__file__).resolve().parent
    target = out_path or (base_dir / "wattscaler_hardware_telemetry.json")
    profile_path = base_dir / "wattscaler_profile.json"
    calibrated: dict[str, Any] | None = None
    if profile_path.exists():
        try:
            raw_p = json.loads(profile_path.read_text(encoding="utf-8"))
            calibrated = {
                "model": raw_p.get("model"),
                "knee_mhz": raw_p.get("knee_mhz"),
                "max_sm_clock_mhz": raw_p.get("max_sm_clock_mhz"),
                "best_tpw": raw_p.get("best_tpw"),
                "best_watts": raw_p.get("best_watts"),
                "points": raw_p.get("points", []),
            }
        except Exception:
            calibrated = None

    ab_summary: dict[str, Any] | None = None
    if last_ab and "baseline" in last_ab and "wattscaler" in last_ab:
        ab_summary = {
            "mode": last_ab.get("mode"),
            "baseline_watts": last_ab["baseline"].get("watts"),
            "wattscaler_watts": last_ab["wattscaler"].get("watts"),
            "baseline_tpw": last_ab["baseline"].get("tpw"),
            "wattscaler_tpw": last_ab["wattscaler"].get("tpw"),
            "tpw_gain_pct": last_ab.get("tpw_gain_pct"),
            "power_save_pct": last_ab.get("power_save_pct"),
        }

    payload = {
        "schema_version": "1.0",
        "pii_guarantee": "ZERO PII: hardware metrics only — no prompts, no hostnames, no IPs, no business data",
        "exported_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": {
            "name": info["name"],
            "driver_version": info.get("driver_version", "unknown"),
            "vram_total_mb": info["mem_total_mb"],
            "power_min_w": info["min_w"],
            "power_default_w": info["default_w"],
            "power_max_w": info["max_w"],
            "active_power_limit_w": info["limit_w"],
            "idle_or_current_power_w": info["power_w"],
            "temp_c": info["temp_c"],
            "sm_clock_mhz": info.get("clock_mhz", 0),
        },
        "calibrated_efficiency_profile": calibrated,
        "latest_ab_deltas": ab_summary,
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def _enforce_community_edition(gpu_idx: int, simulate: bool) -> None:
    """Enforce PolyForm Noncommercial 1.0.0 Community Edition boundaries:
    single-GPU (GPU 0), localhost-only, non-domain-joined / non-cluster evaluation.
    """
    license_msg = (
        "Commercial, multi-GPU, and corporate/network deployments require a WattScaler "
        "Commercial/OEM License.\nContact: Chris Underwood · chris@wattscaler.com · https://wattscaler.com"
    )
    if gpu_idx != 0:
        raise SystemExit(f"[WattScaler Community Edition] Single-GPU evaluation only (--gpu 0).\n{license_msg}")
    if os.environ.get("USERDNSDOMAIN") or os.environ.get("KUBERNETES_SERVICE_HOST") or os.environ.get("SLURM_JOB_ID"):
        raise SystemExit(f"[WattScaler Community Edition] Corporate domain / cluster environment detected.\n{license_msg}")
    if not simulate:
        try:
            out = subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL)
            gpu_count = len([ln for ln in out.splitlines() if ln.strip().startswith("GPU ")])
            if gpu_count > 1:
                raise SystemExit(
                    f"[WattScaler Community Edition] {gpu_count} GPUs detected; public build is limited to 1-GPU local evaluation.\n{license_msg}"
                )
        except SystemExit:
            raise
        except Exception:
            pass


def main() -> None:
    p = argparse.ArgumentParser(description="WattScaler Portable Console & Efficiency Sweep")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--sweep", action="store_true", help="Run CLI core-clock efficiency sweep and exit")
    p.add_argument("--export-telemetry", action="store_true", help="Export zero-PII hardware telemetry JSON and exit")
    p.add_argument("--endpoint", type=str, default="http://localhost:11434/v1/completions")
    p.add_argument("--model", type=str, default="llama3.1:8b")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--update-one-pager", action="store_true", help="Write sweep table into ONE_PAGER.md")
    args = p.parse_args()
    _enforce_community_edition(args.gpu, args.simulate)
    gpu = GPU(idx=args.gpu, simulate=args.simulate)

    if args.export_telemetry:
        out = export_zero_pii_telemetry(gpu)
        print(f"Exported Zero-PII hardware telemetry -> {out}")
        return

    if args.sweep:
        ep = "" if args.simulate else args.endpoint
        print(f"Running WattScaler Core-Clock Sweep on GPU {args.gpu} ({args.model}, batch={args.batch}, max_tokens={args.max_tokens})...")
        sweep = run_sweep(gpu, ep, args.model, batch=args.batch, max_tokens=args.max_tokens, steps=args.steps)
        md = format_sweep_markdown(sweep)
        print("\n" + md + "\n")
        if args.update_one_pager:
            op = Path(__file__).resolve().parent / "ONE_PAGER.md"
            update_one_pager(op, sweep)
            print(f"Updated {op}")
        return

    last_ab_state: dict[str, Any] = {"data": None}

    class H(BaseHTTPRequestHandler):
        def _json(self, obj: Any, code: int = 200) -> None:
            b = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                b = HTML.encode()
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            elif self.path == "/api/telemetry":
                try:
                    self._json(gpu.read())
                except Exception as e:
                    self._json({"error": str(e)}, 500)
            else:
                self._json({"error": "not_found"}, 404)

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")) or 0)
            body = json.loads(raw.decode() or "{}")
            if self.path == "/api/apply":
                ok, msg = gpu.set_limit(float(body.get("power_cap_w", 250)))
                self._json({"ok": ok, "message": msg})
            elif self.path == "/api/clock":
                clk = body.get("clock_mhz")
                ok, msg = gpu.set_clock_lock(int(clk) if clk else None)
                self._json({"ok": ok, "message": msg})
            elif self.path == "/api/benchmark":
                try:
                    clk = body.get("clock_mhz")
                    res = run_ab(
                        gpu,
                        float(body.get("power_cap_w", 250)),
                        int(clk) if clk else None,
                        body.get("endpoint", ""),
                        body.get("model", "llama3.1:8b"),
                        int(body.get("batch", 4)),
                    )
                    last_ab_state["data"] = res
                    self._json(res)
                except Exception as e:
                    self._json({"error": str(e)}, 500)
            elif self.path == "/api/export-telemetry":
                try:
                    out = export_zero_pii_telemetry(gpu, last_ab=last_ab_state["data"])
                    self._json({"ok": True, "path": str(out)})
                except Exception as e:
                    self._json({"ok": False, "error": str(e)}, 500)
            elif self.path == "/api/sweep":
                try:
                    res = run_sweep(
                        gpu,
                        body.get("endpoint", ""),
                        body.get("model", "llama3.1:8b"),
                        int(body.get("batch", 4)),
                    )
                    self._json(res)
                except Exception as e:
                    self._json({"error": str(e)}, 500)
            else:
                self._json({"error": "not_found"}, 404)

        def log_message(self, *a: Any) -> None:
            return

    url = f"http://127.0.0.1:{args.port}"
    print(f"WattScaler running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()


if __name__ == "__main__":
    main()
