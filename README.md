# WattScaler

**3-State Dual-Knee NVML Controller (`2250 / 1500 MHz`, `1.59 ms` native switching) — zero dependencies, zero changes to Ollama/vLLM.**

> **Notice — Public Single-GPU Evaluation Harness Only:** This public repository is released under the **PolyForm Noncommercial 1.0.0** license strictly for **local, single-GPU (`--gpu 0`, `127.0.0.1` only) testing and benchmark verification**. It intentionally blocks multi-GPU servers, remote/LAN upstreams, Active Directory domains, and Kubernetes/Slurm clusters. The **production WattScaler Commercial & OEM Engine** (private compiled native Rust binary, multi-GPU disaggregation, corporate network & datacenter support) is maintained in a private repository — contact **Chris Underwood** (`chris@wattscaler.com` · `678-857-8090` · **[wattscaler.com](https://wattscaler.com)**) for commercial evaluation or OEM licensing.

> **Breakthrough on RTX 5070 (`llama3.1:8b`):** WattScaler Dual-Knee uses **less total energy (`415.0 J`) than even Static `1500 MHz` (`436.5 J`)** while cutting TTFT latency penalty by **5.6×** (`+9.9%` vs. `+55.6%`), and delivers **4× the dollar and heat savings of `nvidia-smi -pl`** (`-50.4%` active power, `+58–62%` tok/W on batched decode).

---

## Why WattScaler?

Modern NVIDIA GPUs enforce a hard `nvidia-smi -pl` power-limit floor (e.g., **175 W** on an RTX 5070, 70% of 250 W TDP). For on-premise AI appliances deployed in clinics, warehouses, retail back-offices, and dense 15A edge racks, that floor leaves massive efficiency on the table:

- **Prefill** (reading a long prompt / RAG context) is **compute-bound** — it needs full SM boost clocks to keep Time-to-First-Token (TTFT) fast.
- **Decode** (generating output tokens) is **memory-bandwidth-bound** — GDDR7 runs at full speed even when SM clocks are locked to `1200–1500 MHz`, cutting voltage/power dramatically with almost zero throughput loss.

WattScaler sits as a transparent, **zero-dependency Python 3** streaming proxy (`nvml.dll` / `libnvidia-ml.so.1` via `ctypes`) in front of Ollama or any OpenAI-compatible server:
1. Unlocks GPU SM clocks in parallel as a request arrives (**Prefill**).
2. Locks SM clocks to the efficiency knee on the **first streamed token** (**Decode**) in **< 2 ms** via native NVML (`nvmlDeviceSetGpuLockedClocks`).
3. Always resets clocks (`nvmlDeviceResetGpuLockedClocks`) on idle or disconnect.

---

## Verified RTX 5070 Benchmarks (`llama3.1:8b`)

**At a glance — three real-world regimes tested on live RTX 5070 hardware (`1.59 ms` native NVML switch):**
1. **Batched Decode (Normal Multi-User Chat / Agents):** **`+58.2–62.0%` tok/W**, **`-46.1%` to `-50.4%` power** (**4× better than `nvidia-smi -pl`**).
2. **Long-Prompt RAG (`2.5k in → 256 out`, cache-busted, Dual-Knee `2250/1500 MHz`):** **`+32.1%` tok/W**, **`-35.2%` power**, **`415.0 J` total energy** (lower than even Static 1500 MHz's `436.5 J`!), **`+9.9%` TTFT** (vs. `+55.6%` slower for Static Lock).
3. **4-User Staggered Concurrent RAG Stress (Dual-Knee `2250/1500 MHz`):** **`+22.3%` tok/W**, **`-29.7%` power** (`171.9 W → 120.9 W`), **`-18.2%` total energy**, with **3× tighter P95 TTFT** than Static Lock (`+16.3%` vs. `+46.3%`).

### 1. Stock vs. `-pl 175 W` vs. WattScaler `-lgc 1200 MHz` (`llama3.1:8b`, Batch 4, `max_tokens=256`, 100 ms Active Sampling)
Standard `nvidia-smi -pl 175` only saves **12.8%** power ($42/yr per GPU), whereas WattScaler's `1200 MHz` core-clock lock cuts active GPU power in **half (`-50.4%`, `84.2 W`)**, jumps efficiency to **`+58.2%` Tokens/Watt** (`+62.0%` at `92.3 W` across the full sweep), and delivers **4× the dollar and heat savings**:

| Metric | Stock (250 W Unlocked) | `-pl 175 W` Only | **WattScaler `-lgc 1200 MHz`** ⭐ |
|---|---:|---:|---:|
| **Avg Active Power** | `169.8 W` | `145.8 W` (`-12.8%`) | **`84.2 W` (`-50.4%`)** |
| **Tokens / Watt** | `0.5522` | `0.6431` (`+14.8%`) | **`0.8734` (`+58.2%`)** |
| **Joules / Token** | `1.811 J` | `1.555 J` (`-12.9%`) | **`1.145 J` (`-36.8%`)** |
| **Throughput** | `93.77 tok/s` | `93.79 tok/s` (`+0.1%`) | `73.56 tok/s` (`-21.6%`) |
| **Annual $ Saved / GPU** *(1.4 PUE, $0.16/kWh)* | — | `$42/yr` | **`$168/yr` (4× more)** |
| **Heat Avoided / GPU** | — | `73 BTU/hr` | **`292 BTU/hr` (4× more)** |
| **GPU Power Budget / 15A Circuit (GPU-only, 1,440 W)** | `8 GPUs` | `9 GPUs` | **`17 GPUs` (2.1× density)** |

*\*System-level circuit math: including ~120 W host/CPU overhead, a 4-GPU edge box drops from ~800 W to ~460 W, fitting **3× nodes (12 GPUs)** per 15A circuit instead of **1× node (4 GPUs)**.*

### 2. Prefill Knee Discovery (`--sweep-prefill`, `llama3.1:8b`, ~2.5k-tok cache-busted)
| Prefill Clock | TTFT (ms) | TTFT vs. Stock | Prefill Power | Power Saved |
|---|---:|---:|---:|---:|
| **Unlocked** | `924.2` | `+0.0%` | `158.7 W` | `+0.0%` |
| **2400 MHz** | `1,040.0` | `+12.5%` | `124.5 W` | `+21.5%` |
| **2250 MHz** ⭐ | **`1,083.4`** | `+17.2%` | **`108.7 W`** | **`+31.5%`** |
| **2100 MHz** | `1,181.1` | `+27.8%` | `98.2 W` | `+38.1%` |
| **1950 MHz** | `1,257.3` | `+36.0%` | `92.3 W` | `+41.9%` |

### 3. 3-Way Cache-Busted Long-Prompt RAG Proof (Dual-Knee `2250 / 1500 MHz`, ~2.5k in → 256 out, 50 ms NVML)
Per-run UUID nonce busts Ollama's KV cache on every request (`num_ctx=4096`, 3 warm runs per mode, `1.59 ms` native NVML switch):

| Mode | TTFT | TTFT vs. Stock | Avg Active Power | Total Energy | Tokens/Watt | Tok/W Gain |
|---|---:|---:|---:|---:|---:|---:|
| **A. Stock (Unlocked)** | `939.6 ms` | `0.0%` | `171.4 W` | `586.5 J` | `0.5992` | `0.0%` |
| **B. Static Lock (`1500 MHz`)** | `1,461.7 ms` | `+55.6%` | `100.5 W` | `436.5 J` | `0.8811` | `+47.0%` |
| **C. WattScaler Dual-Knee (`2250/1500 MHz`)** ⭐ | **`1,032.2 ms`** | **`+9.9%`** | **`111.1 W` (`-35.2%`)** | **`415.0 J` (`-29.2%`)** | **`0.7919`** | **`+32.1%`** |

### 4. 4-User Staggered Concurrent RAG Stress (`--concurrent-stress`, Dual-Knee `2250 / 1500 MHz`, 400 ms stagger)
Proves atomic `prefill_inflight` tracking + 3-state Dual-Knee control under overlapping 2.5k-token bursts (`Peak prefill_inflight: 3`, `Final phase: IDLE`):

| Mode | Avg TTFT | P95 TTFT | Agg tok/s | Avg Power | Total Energy | Tokens/Watt | P95 TTFT vs. Stock | Tok/W Gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. Stock (Unlocked)** | `5,289 ms` | `9,659 ms` | `77.05` | `171.9 W` | `2,285 J` | `0.4481` | `0.0%` | `0.0%` |
| **B. Static Lock (`1500 MHz`)** | `7,763 ms` | `14,134 ms` | `55.34` | `96.8 W` | `1,791 J` | `0.5718` | `+46.3%` | `+27.6%` |
| **C. WattScaler Dual-Knee (`2250/1500 MHz`)** ⭐ | **`6,126 ms`** | **`11,231 ms`** | **`66.24`** | **`120.9 W` (`-29.7%`)** | **`1,868 J` (`-18.2%`)** | **`0.5481`** | **`+16.3%`** | **`+22.3%`** |

### 5. 74B Sparse MoE Proof on Magnitude (`NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`, Rust Daemon, 50 ms NVML)
Proves WattScaler is **backend-agnostic and architecture-agnostic** — cutting a 74B MoE model to **68.2 W (`-39.7%` power, `+56.4%` tok/W)** while retaining **94% of Stock decode speed**:

| Mode | TTFT (ms) | Decode tok/s | Avg Power | Total Energy | Tokens/Watt | TTFT vs. Stock | Tok/W Gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A. Stock (Unlocked)** | `2,301.4` | `9.68` | `113.1 W` | `546.2 J` | `0.0856` | `+0.0%` | `+0.0%` |
| **B. Static Lock (`1500 MHz`)** | `3,928.7` | `8.93` | `54.8 W` | `353.6 J` | `0.1629` | `+70.7%` | `+90.3%` |
| **C. WattScaler Dual-Knee (`2250/1500 MHz`)** ⭐ | **`2,735.9`** | **`9.10`** | **`68.2 W` (`-39.7%`)** | **`369.7 J` (`-32.3%`)** | **`0.1339`** | **`+18.9%` (3.7× tighter)** | **`+56.4%`** |

---

## 60-Second Reproduction (Windows / Linux + NVIDIA GPU + Ollama)

**Prerequisites:** Python 3.10+, NVIDIA GPU driver (`nvml.dll` / `libnvidia-ml.so.1`), [Ollama](https://ollama.com) running on `http://127.0.0.1:11434`.  
*(Run from an **Administrator PowerShell** on Windows or `sudo` on Linux to allow NVML clock locking.)*

```powershell
# 1. Pull the reference model
ollama pull llama3.1:8b

# 2. Verify native NVML telemetry & sub-2ms clock-lock latency
python nvml_ctrl.py

# 3. Run the 3-way cache-busted RAG proof benchmark (Stock vs Static vs Phase-Aware)
python wattscaler_proxy.py --phase-bench --model llama3.1:8b --knee 1500

# 4. Run the 5-point core-clock efficiency sweep
python wattscaler.py --sweep --model llama3.1:8b --batch 4 --max-tokens 256

# 5. Or launch the live web console (http://127.0.0.1:8080) or streaming proxy (:11435)
python wattscaler.py
python wattscaler_proxy.py --knee 1500
```

---

## Repository Layout
- `nvml_ctrl.py` — Zero-dependency `ctypes` wrapper for `nvml.dll` / `libnvidia-ml.so.1` (power, temp, SM clock, sub-ms lock/unlock).
- `wattscaler_proxy.py` — Phase-aware HTTP streaming proxy (`:11435` → Ollama `:11434`), `--calibrate` auto-calibration, thermal watchdog, Prometheus `/metrics`, `/wattscaler/stats`, and `--phase-bench` 3-way RAG harness.
- `wattscaler.py` — Single-file local web dashboard (`:8080`) with live telemetry, power-cap & core-clock sliders, **Fleet & Facility ROI Calculator**, and `--sweep` CLI.
- `DEPLOY_APPLIANCE.md` — **[Turnkey 10-Minute On-Premise Appliance Deployment Guide](DEPLOY_APPLIANCE.md)** (late-2026 hardware blueprints, Open WebUI setup, Windows Service & Linux `systemd` units).
- `CLIENT_INTAKE_AND_SOW.md` — **[10-Minute Client Intake, Pass-Through Hardware Tiers & Low-Touch SOW](CLIENT_INTAKE_AND_SOW.md)** (MSP / integrator scoping & commercial pricing).
- `ONE_PAGER.md` — Technical partner & OEM benchmark brief.

---

## Enterprise Readiness: Validity · Ease of Use · Implementation · Maintenance

| Pillar | Enterprise Guarantee | Exact Command / Endpoint |
|---|---|---|
| **Validity** | Self-verifying audit report (HTML + JSON) with GPU, driver/NVML versions, per-run UUID cache-busting, 50 ms NVML sampling, and $/yr + BTU/hr proof | `python wattscaler_proxy.py --phase-bench --report` |
| **Ease of Use** | Zero-config installers auto-verify Python + `nvidia-smi`, calibrate knees, install 24/7 background service, and print the 1-line OpenAI base URL | `.\install.ps1` (Windows) · `sudo ./install.sh` (Linux) |
| **Implementation** | Fail-open streaming proxy: if NVML ever degrades or lacks permissions, inference never drops; exposes enterprise `/healthz` + Prometheus `/metrics` | `GET http://127.0.0.1:11435/healthz` & `/metrics` |
| **Maintenance** | Built-in 78°C thermal watchdog, Zero-PII hardware telemetry export, and low-touch remote support (no on-site truck rolls) | `python wattscaler.py --export-telemetry` |

---

## Public Core vs. Telemetry Partner Roadmap (v2.0+)

| Capability | Public v1.0 Core (This Repo) | v2.0+ Founding & Telemetry Partner Exclusives |
|---|---|---|
| **Phase-Aware NVML Control** | Single-GPU sub-2ms Prefill/Decode proxy (`wattscaler_proxy.py`) | **Multi-GPU Prefill/Decode Disaggregation & Mixed-GPU Fleet Balancing** |
| **Calibration & Telemetry** | `--calibrate`, live ROI calculator, thermal watchdog, Prometheus `/metrics`, `--export-telemetry` | **Predictive GPU Failure & XID Pre-Emption** (trained on anonymized fleet telemetry) |
| **Model Efficiency** | Fixed model endpoint pass-through | **SLA-Aware Dynamic Model/Quantization Routing** (+2–4× stacked Tok/W) |
| **Facility & Power Integration** | Static 15A/20A circuit budgeting | **Rack/Building Circuit & Utility Peak-Tariff Demand-Response Orchestrator** |
| **Hardware Support** | NVIDIA GPUs (`nvml.dll` / `libnvidia-ml.so.1`) | **Cross-Vendor Silicon Support** (NVIDIA + AMD ROCm) |

> **Zero-PII Guarantee:** WattScaler never collects prompts, documents, hostnames, or business data. Partners can run `python wattscaler.py --export-telemetry` (or click **Export Zero-PII Hardware Profile** in the dashboard) to inspect every byte of `wattscaler_hardware_telemetry.json` before sharing anonymized silicon/power/thermal telemetry in exchange for priority access to v2.0+ releases, custom SKU tuning, and category exclusivity.

---

## Founding Partner Program & Commercial / OEM Licensing

This repository is released for **non-commercial evaluation and reproducible benchmarking** so engineering teams can verify these numbers on their own GPUs in 60 seconds.

For **production deployments, Server OEMs, Neoclouds, and On-Premise Integrators (warehouses, healthcare, regulated edge)**, we are opening **3 Founding Partner slots** for Q1:
- **Multi-GPU & vLLM/Linux Engine:** Sub-2ms native NVML phase-aware control across multi-GPU nodes with zero-config auto-calibration for your exact GPU SKUs (RTX 4090/5070/5090, L40S, H100/H200).
- **Turnkey On-Premise Appliance Daemon:** Air-gapped Windows Service / Linux `systemd` runtime with thermal/XID self-healing and hard 15A/20A circuit budgets.
- **Category Exclusivity & Strategic Priority:** Protected vertical/regional exclusivity during pilot plus priority access to commercial OEM licensing and strategic IP opportunities.

**To request a Founding Partner slot:** Contact **Chris Underwood** (`chris@wattscaler.com` · `678-857-8090`), visit **[wattscaler.com](https://wattscaler.com)**, or open a [GitHub Issue labeled `commercial-eval`](https://github.com/chrisu2/wattscaler/issues/new?labels=commercial-eval&title=Founding+Partner+Inquiry) with:
1. Your GPU model(s) and count
2. Inference stack (`vLLM`, `Ollama`, `llama.cpp`, `TensorRT-LLM`)
3. Deployment environment (on-prem edge appliance vs. datacenter rack)
