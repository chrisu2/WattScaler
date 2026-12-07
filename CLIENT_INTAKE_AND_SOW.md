# WattScaler — Client Intake, Reference Hardware & Low-Touch SOW

A standardized, 10-minute discovery and low-touch deployment framework for **MSPs, Warehouse/Clinic Integrators, and Enterprise Edge Teams** standing up power-capped, air-gapped local AI appliances.

---

## 1. 10-Minute Client Intake (6 Discovery Questions)

| # | Discovery Question | What to Capture | Sizing Impact |
|---|---|---|---|
| **1** | **Primary Workload** | Document/EMR summarization, RAG over SOPs/logs, vision/OCR, or internal chat/code? | Determines model class (`8B` vs `32B–70B`) and context length (`4k–32k`) |
| **2** | **Peak Concurrency** | How many simultaneous users or automated jobs hit the box during peak shift? | Sets VRAM headroom, GPU count, and phase-aware batching targets |
| **3** | **Security & Air-Gap** | HIPAA / FDA 21 CFR Part 11 / ITAR / zero cloud egress required? | Confirms 100% local Ollama/vLLM + local Open WebUI with zero external calls |
| **4** | **Power & Closet Limits** | Standard 15A/120V office outlet (1,440 W safe), 20A (1,920 W), or datacenter rack? Acoustic limits? | Sets WattScaler core-clock knee (`1200–1500 MHz`), thermal cap (`78°C`), and chassis |
| **5** | **App Integration** | Browser UI (Open WebUI) or API integration into ERP, EMR, WMS, or camera pipeline? | Points existing OpenAI-compatible clients to `http://127.0.0.1:11435/v1` |
| **6** | **Existing GPUs vs. New Box** | Do you already own NVIDIA GPUs to retrofit, or need a turnkey new appliance? | `$0` HW capex retrofit vs. direct-vendor pass-through hardware tier |

---

## 2. Late-2026 Reference Hardware Tiers (Direct Vendor Pass-Through)

> **Hardware Procurement Policy:** All new hardware is billed strictly as **direct vendor pass-through**—the customer purchases directly from Dell, Supermicro, or an authorized distributor at list/contract pricing. All hardware warranties and RMAs remain directly with the server OEM.

| Tier | Reference Configuration | Est. Direct Hardware Cost (Late 2026) | Typical Use Case |
|---|---|---:|---|
| **Tier 0 — Existing GPU Retrofit** | Customer's existing NVIDIA GPUs (RTX 4090/5070/5090, L40S, H100) | **$0 HW Capex** | Instant `-37%` to `-50%` power reduction & thermal/acoustic relief on deployed nodes |
| **Tier 1 — Quiet Clinic / Office Box** | 1× RTX 5070 / 5070 Ti (12–16 GB), 32–64 GB DDR5, quiet tower | **$2,500 – $4,500** | HIPAA-local dictation, EMR summaries, quiet 15A office circuits |
| **Tier 2 — Warehouse Edge Node** | 2× RTX 5090 or 2× L40S, 128 GB RAM, workstation / 2U | **$18,000 – $28,000** | Multi-user shift-log RAG, barcode/WMS automation, cold-chain alerts |
| **Tier 3 — Enterprise Dept Server** | 4× L40S, 256–512 GB ECC DDR5, 2U/4U rack server | **$50,000 – $70,000** | Department-wide private LLM, 70B models, dense 15A/20A rack deployments |

---

## 3. Commercial Pricing & Low-Touch Statement of Work (SOW)

Designed for predictable margin and **zero on-site truck rolls**:

| Line Item | Fee | Scope & SLA |
|---|---:|---|
| **One-Time Stand-Up & Calibration** | **$2,500 – $7,500** | Remote installation of Ollama/vLLM + Open WebUI + WattScaler NVML proxy, `--calibrate` efficiency-knee tuning on site silicon, 3-way A/B proof report, Windows Service / Linux `systemd` setup, and Prometheus `/metrics` hookup |
| **Annual License & Remote Maintenance** | **$3,000 – $6,000 / yr / node** | Commercial WattScaler runtime license, thermal watchdog & driver-update compatibility, quarterly model/calibration check-ins, and **next-business-day remote support** (no on-site truck rolls; hardware RMAs handled by OEM) |

---

## 4. Founding Partner Zero-PII Telemetry Opt-In (v2.0+ Access)

Partners may optionally run `python wattscaler.py --export-telemetry` (or click **Export Zero-PII Hardware Profile** in the console) to generate a human-readable `wattscaler_hardware_telemetry.json` containing **only** anonymized silicon/power/thermal metrics (**zero prompts, zero hostnames, zero IPs, zero business data**).

Opting in unlocks **Founding Partner** benefits:
- Priority access to **v2.0+ exclusives** (Predictive XID/Failure Pre-Emption, Multi-GPU Prefill/Decode Disaggregation, SLA-Aware Dynamic Model Routing, Utility Peak-Tariff Demand-Response, and AMD ROCm support).
- Custom SKU calibration and protected vertical/regional category exclusivity during pilot.

---
**Website:** [wattscaler.com](https://wattscaler.com) · **Repo:** [github.com/chrisu2/wattscaler](https://github.com/chrisu2/wattscaler) · **Contact:** Chris Underwood · `chris@wattscaler.com` · `678-857-8090`
