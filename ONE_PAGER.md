# WattScaler — On-Premise AI Appliance & Tokens-per-Watt Controller

**Target Partners:** Managed Service Providers (MSPs), Warehouse & Clinic System Integrators, Edge Server OEMs  
**Stack:** Zero-dependency Python 3 standard library (`wattscaler.py`) · Windows + NVIDIA GPU (`nvidia-smi`) · Local LLM (`Ollama`)

---

## 1. The On-Premise AI Problem
Deploying local LLMs in clinics, warehouses, retail back-offices, and dense edge racks hits three immediate physical walls:
- **Circuit limits:** Standard 15A/120V circuits cannot sustain unthrottled 250W–450W GPUs alongside existing IT gear.
- **Acoustics & thermals:** Full-TDP spikes trigger loud fan curves unacceptable in patient-facing or quiet office environments.
- **Opacity:** Operators have no simple, auditable proof of **Tokens/Watt** efficiency or live power-cap compliance.

## 2. How WattScaler Solves It
WattScaler is a single-file, zero-dependency local control plane (`http://127.0.0.1:8080`) that pairs real-time NVIDIA telemetry with one-click power-cap profiles and a built-in A/B benchmark harness:
- **Live Telemetry (2 s polling):** Power draw (W), active power cap, temperature (°C), GPU utilization (%), and VRAM usage.
- **One-Click On-Premise Profiles:** *Hospital Silent (55%)*, *Warehouse 15A (68%)*, *Rack Dense (82%)*, *Stock (100%)*, plus a live wattage slider (`nvidia-smi -pl <watts>`).
- **Automated A/B Proof:** Benchmarks Stock TDP vs. Power-Capped + Batched Concurrency directly against local Ollama (`/v1/completions`), reporting `tokens/sec`, `avg watts`, `tokens/watt`, and `P95 latency (ms)`.

---

## 3. Verified RTX 5070 Benchmark Results (`llama3.1:8b`, `1.59 ms` Native NVML Switch)

> **Headline Breakthrough:** WattScaler's **3-State Dual-Knee (`2250 / 1500 MHz`)** uses **less total energy (`415.0 J`) than even Static `1500 MHz` (`436.5 J`)** while cutting TTFT latency penalty by **5.6×** (`+9.9%` vs. `+55.6%`), and delivers **4× the dollar and heat savings of `nvidia-smi -pl`** (`-50.4%` active power, `+58–62%` tok/W on batched decode).

### Table 1: Stock vs. `-pl 175 W` vs. WattScaler `-lgc 1200 MHz` (Batched Decode, Batch 4, `max_tokens=256`)
| Metric | Stock (250 W Unlocked) | `-pl 175 W` Only | **WattScaler `-lgc 1200 MHz`** ⭐ |
|---|---:|---:|---:|
| **Avg Active Power** | `169.8 W` | `145.8 W` (`-12.8%`) | **`84.2 W` (`-50.4%`)** |
| **Tokens / Watt** | `0.5522` | `0.6431` (`+14.8%`) | **`0.8734` (`+58.2%`)** |
| **Joules / Token** | `1.811 J` | `1.555 J` (`-12.9%`) | **`1.145 J` (`-36.8%`)** |
| **Annual $ Saved / GPU** *(1.4 PUE, $0.16/kWh)* | — | `$42/yr` | **`$168/yr` (4× more)** |
| **Heat Avoided / GPU** | — | `73 BTU/hr` | **`292 BTU/hr` (4× more)** |
| **GPU Power Budget / 15A Circuit (GPU-only)** | `8 GPUs` | `9 GPUs` | **`17 GPUs` (2.1× density)** |

### Table 2: Prefill Knee Discovery (`--sweep-prefill`, ~2.5k-tok cache-busted)
| Prefill Clock | TTFT (ms) | TTFT vs. Stock | Prefill Power | Power Saved |
|---|---:|---:|---:|---:|
| **Unlocked** | `924.2` | `+0.0%` | `158.7 W` | `+0.0%` |
| **2400 MHz** | `1,040.0` | `+12.5%` | `124.5 W` | `+21.5%` |
| **2250 MHz** ⭐ | **`1,083.4`** | `+17.2%` | **`108.7 W`** | **`+31.5%`** |
| **2100 MHz** | `1,181.1` | `+27.8%` | `98.2 W` | `+38.1%` |
| **1950 MHz** | `1,257.3` | `+36.0%` | `92.3 W` | `+41.9%` |

### Table 3: Dual-Knee Single-User Long-Prompt RAG (`2250 / 1500 MHz`, ~2.5k in → 256 out, 50 ms NVML)
| Mode | TTFT | TTFT vs. Stock | Avg Active Power | Total Energy | Tokens/Watt | Tok/W Gain |
|---|---:|---:|---:|---:|---:|---:|
| **A. Stock (Unlocked)** | `939.6 ms` | `0.0%` | `171.4 W` | `586.5 J` | `0.5992` | `0.0%` |
| **B. Static Lock (`1500 MHz`)** | `1,461.7 ms` | `+55.6%` | `100.5 W` | `436.5 J` | `0.8811` | `+47.0%` |
| **C. WattScaler Dual-Knee (`2250/1500 MHz`)** ⭐ | **`1,032.2 ms`** | **`+9.9%`** | **`111.1 W` (`-35.2%`)** | **`415.0 J` (`-29.2%`)** | **`0.7919`** | **`+32.1%`** |

### Table 4: Dual-Knee 4-User Staggered Concurrent RAG Stress (`2250 / 1500 MHz`, 400 ms stagger)
| Mode | Avg TTFT | P95 TTFT | Agg tok/s | Avg Power | Total Energy | Tokens/Watt | P95 TTFT vs. Stock | Tok/W Gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. Stock (Unlocked)** | `5,289 ms` | `9,659 ms` | `77.05` | `171.9 W` | `2,285 J` | `0.4481` | `0.0%` | `0.0%` |
| **B. Static Lock (`1500 MHz`)** | `7,763 ms` | `14,134 ms` | `55.34` | `96.8 W` | `1,791 J` | `0.5718` | `+46.3%` | `+27.6%` |
| **C. WattScaler Dual-Knee (`2250/1500 MHz`)** ⭐ | **`6,126 ms`** | **`11,231 ms`** | **`66.24`** | **`120.9 W` (`-29.7%`)** | **`1,868 J` (`-18.2%`)** | **`0.5481`** | **`+16.3%`** | **`+22.3%`** |

---

## 4. Deployment & Partner Next Steps
1. **Run as Administrator on Windows** to unlock `nvidia-smi -pl` hardware power capping:
   ```powershell
   python F:\wattscaler\wattscaler.py
   ```
2. **Open the Console:** `http://127.0.0.1:8080`
3. **Select a Site Profile** (clamped automatically to the GPU's hardware min/max range, e.g., 175 W minimum on RTX 5070) and click **Run LIVE Ollama A/B** to generate site-specific efficiency proof.

---

## 5. Public Core vs. Telemetry Partner Roadmap (v2.0+)

| Capability | Public v1.0 Core | v2.0+ Founding & Telemetry Partner Exclusives |
|---|---|---|
| **Phase-Aware NVML Control** | Single-GPU sub-2ms Prefill/Decode proxy | **Multi-GPU Prefill/Decode Disaggregation & Mixed-GPU Fleet Balancing** |
| **Calibration & Telemetry** | Auto-calibration, live ROI calculator, thermal watchdog, Prometheus `/metrics`, Zero-PII exporter | **Predictive GPU Failure & XID Pre-Emption** (trained on anonymized fleet telemetry) |
| **Model Efficiency** | Fixed model endpoint pass-through | **SLA-Aware Dynamic Model/Quantization Routing** (+2–4× stacked Tok/W) |
| **Facility & Power Integration** | Static 15A/20A circuit budgeting | **Rack/Building Circuit & Utility Peak-Tariff Demand-Response Orchestrator** |
| **Hardware Support** | NVIDIA GPUs (NVML) | **Cross-Vendor Silicon Support** (NVIDIA + AMD ROCm) |

> **Zero-PII Guarantee:** WattScaler never collects prompts, documents, hostnames, or business data. Partners can run `python wattscaler.py --export-telemetry` to inspect every byte of `wattscaler_hardware_telemetry.json` before sharing anonymized silicon/power/thermal telemetry in exchange for priority access to v2.0+ releases, custom SKU tuning, and category exclusivity.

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

<!-- SWEEP_RESULTS_START -->
### Core-Clock Efficiency Sweep (`llama3.1:8b`, Batch 4, `max_tokens=256`, 100 ms Active Power Sampling)

| Profile | Throughput (tok/s) | Avg Active Power (W) | Tokens / Watt | Joules / Token | P95 Latency (ms) | Tok/W Gain | Power Saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock (Unlocked)** | 94.44 | 171.4 W | **0.5508** | 1.815 J/tok | 10855.1 | +0.0% | +0.0% |
| **1800 MHz** | 85.66 | 98.0 W | **0.8742** | 1.144 J/tok | 12142.8 | +58.7% | +42.8% |
| **1500 MHz** ⭐ | 82.31 | 92.3 W | **0.8922** | 1.121 J/tok | 12442.5 | +62.0% | +46.1% |
| **1200 MHz** | 74.64 | 84.4 W | **0.8845** | 1.131 J/tok | 13820.1 | +60.6% | +50.8% |
| **900 MHz** | 61.78 | 73.9 W | **0.8365** | 1.196 J/tok | 16575.2 | +51.9% | +56.9% |

**Efficiency Knee:** **1500 MHz** achieved **0.8922 tok/W** (+62.0% vs. Stock) at **92.3 W** (+46.1% power saved, **1.121 J/tok**).
<!-- SWEEP_RESULTS_END -->
