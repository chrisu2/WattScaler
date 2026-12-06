# WattWise — On-Premise AI Appliance & Tokens-per-Watt Controller

**Target Partners:** Managed Service Providers (MSPs), Warehouse & Clinic System Integrators, Edge Server OEMs  
**Stack:** Zero-dependency Python 3 standard library (`wattwise.py`) · Windows + NVIDIA GPU (`nvidia-smi`) · Local LLM (`Ollama`)

---

## 1. The On-Premise AI Problem
Deploying local LLMs in clinics, warehouses, retail back-offices, and dense edge racks hits three immediate physical walls:
- **Circuit limits:** Standard 15A/120V circuits cannot sustain unthrottled 250W–450W GPUs alongside existing IT gear.
- **Acoustics & thermals:** Full-TDP spikes trigger loud fan curves unacceptable in patient-facing or quiet office environments.
- **Opacity:** Operators have no simple, auditable proof of **Tokens/Watt** efficiency or live power-cap compliance.

## 2. How WattWise Solves It
WattWise is a single-file, zero-dependency local control plane (`http://127.0.0.1:8080`) that pairs real-time NVIDIA telemetry with one-click power-cap profiles and a built-in A/B benchmark harness:
- **Live Telemetry (2 s polling):** Power draw (W), active power cap, temperature (°C), GPU utilization (%), and VRAM usage.
- **One-Click On-Premise Profiles:** *Hospital Silent (55%)*, *Warehouse 15A (68%)*, *Rack Dense (82%)*, *Stock (100%)*, plus a live wattage slider (`nvidia-smi -pl <watts>`).
- **Automated A/B Proof:** Benchmarks Stock TDP vs. Power-Capped + Batched Concurrency directly against local Ollama (`/v1/completions`), reporting `tokens/sec`, `avg watts`, `tokens/watt`, and `P95 latency (ms)`.

---

## 3. Reference Hardware & Live Benchmark Results

### Test Bench Hardware
| Spec | Measured Value |
|---|---|
| **GPU** | NVIDIA GeForce RTX 5070 |
| **VRAM** | 12,227 MiB (~12 GB) |
| **Default TDP (Stock)** | 250.0 W |
| **Allowed Power-Cap Range** | 175.0 W – 300.0 W (min = 70% of stock) |
| **Local Inference Engine** | Ollama (`llama3.2:3b`, 2.0 GB, `http://localhost:11434/v1/completions`) |
| **Idle Baseline** | 17.8–23.6 W · 28.5 °C · 0–2% util |

### Live Warm A/B Benchmark (`llama3.2:3b`, Hardware-Capped via Admin PowerShell)
*Verified with `nvidia-smi -pl 175` enforced on live RTX 5070 hardware (`Cap: 175 W`).*

| Metric | Stock (Batch 2, 250 W Cap) | WattWise (Batch 4, 175 W Cap) | Delta |
|---|---|---|---|
| **Throughput** | **49.10 tok/s** | **81.25 tok/s** | **+65.5% (+32.15 tok/s)** |
| **Avg Power** | **88.5 W** | **167.9 W** | +89.7% (hard-capped ≤ 175 W) |
| **Tokens / Watt** | **0.5545 tok/W** | **0.4838 tok/W** | -12.8% |
| **P95 Latency** | **2,644.1 ms** | **3,155.3 ms** | +511.2 ms |

*Takeaway: `llama3.2:3b` is lightweight enough on an RTX 5070 that Batch 2 only draws 88.5 W; doubling concurrency to Batch 4 boosts throughput by **+65.5%** (`81.25 tok/s`) while WattWise's **175 W hardware cap** guarantees the GPU stays strictly under the 175 W circuit ceiling (vs. 250 W stock TDP).*

---

## 4. Deployment & Partner Next Steps
1. **Run as Administrator on Windows** to unlock `nvidia-smi -pl` hardware power capping:
   ```powershell
   python F:\wattwise\wattwise.py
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

> **Zero-PII Guarantee:** WattWise never collects prompts, documents, hostnames, or business data. Partners can run `python wattwise.py --export-telemetry` to inspect every byte of `wattwise_hardware_telemetry.json` before sharing anonymized silicon/power/thermal telemetry in exchange for priority access to v2.0+ releases, custom SKU tuning, and category exclusivity.

---

## Founding Partner Program & Commercial / OEM Licensing

This repository is released for **non-commercial evaluation and reproducible benchmarking** so engineering teams can verify these numbers on their own GPUs in 60 seconds.

For **production deployments, Server OEMs, Neoclouds, and On-Premise Integrators (warehouses, healthcare, regulated edge)**, we are opening **3 Founding Partner slots** for Q1:
- **Multi-GPU & vLLM/Linux Engine:** Sub-2ms native NVML phase-aware control across multi-GPU nodes with zero-config auto-calibration for your exact GPU SKUs (RTX 4090/5070/5090, L40S, H100/H200).
- **Turnkey On-Premise Appliance Daemon:** Air-gapped Windows Service / Linux `systemd` runtime with thermal/XID self-healing and hard 15A/20A circuit budgets.
- **Category Exclusivity & Strategic Priority:** Protected vertical/regional exclusivity during pilot plus priority access to commercial OEM licensing and strategic IP opportunities.

**To request a Founding Partner slot:** Open a [GitHub Issue labeled `commercial-eval`](https://github.com/chrisu2/wattwise/issues/new?labels=commercial-eval&title=Founding+Partner+Inquiry) (or reach out via GitHub Discussions on `chrisu2/wattwise`) with:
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
