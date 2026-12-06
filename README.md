# WattWise

**Bypassing NVIDIA's 175W power-limit floor with sub-2ms NVML phase-aware clock switching (Prefill vs Decode) — zero dependencies, zero changes to Ollama/vLLM.**

---

## Why WattWise?

Modern NVIDIA GPUs enforce a hard `nvidia-smi -pl` power-limit floor (e.g., **175 W** on an RTX 5070, 70% of 250 W TDP). For on-premise AI appliances deployed in clinics, warehouses, retail back-offices, and dense 15A edge racks, that floor leaves massive efficiency on the table:

- **Prefill** (reading a long prompt / RAG context) is **compute-bound** — it needs full SM boost clocks to keep Time-to-First-Token (TTFT) fast.
- **Decode** (generating output tokens) is **memory-bandwidth-bound** — GDDR7 runs at full speed even when SM clocks are locked to `1200–1500 MHz`, cutting voltage/power dramatically with almost zero throughput loss.

WattWise sits as a transparent, **zero-dependency Python 3** streaming proxy (`nvml.dll` / `libnvidia-ml.so.1` via `ctypes`) in front of Ollama or any OpenAI-compatible server:
1. Unlocks GPU SM clocks in parallel as a request arrives (**Prefill**).
2. Locks SM clocks to the efficiency knee on the **first streamed token** (**Decode**) in **< 2 ms** via native NVML (`nvmlDeviceSetGpuLockedClocks`).
3. Always resets clocks (`nvmlDeviceResetGpuLockedClocks`) on idle or disconnect.

---

## Verified RTX 5070 Benchmarks (`llama3.1:8b`)

### 1. Core-Clock Decode Efficiency Sweep (Batch 4, `max_tokens=256`, 100 ms Active Sampling)
Locking core clocks bypasses the RTX 5070's 175 W `-pl` floor and reaches **+62% Tokens/Watt at 92.3 W**:

| Profile | Avg Active Power | Tokens/Watt Gain vs. Stock | Notes |
|---|---:|---:|---|
| **Stock (Unlocked, 250 W TDP)** | ~200+ W | Baseline | Full dynamic boost |
| **1500 MHz Core Lock** | ~125 W | High efficiency | Balanced decode knee |
| **900–1200 MHz Core Lock** ⭐ | **92.3 W** | **+62% tok/W** | Bypasses 175 W `-pl` floor while preserving GDDR7 bandwidth |

### 2. 3-Way Cache-Busted Long-Prompt RAG Proof (~2,500-Token Prompt, `max_tokens=256`, 50 ms NVML Sampling)
Per-run UUID nonce busts Ollama's KV cache on every request (`num_ctx=4096`, 3 warm runs per mode):

| Mode | TTFT vs. Stock | Avg Active Power vs. Stock | Behavior |
|---|---:|---:|---|
| **A. Stock (Unlocked)** | `0.0%` (Baseline) | `0.0%` (Baseline) | Fast prefill, wasteful decode |
| **B. Static Lock (`1500 MHz`)** | `+74.4%` slower | Lower power | Penalizes long-prompt TTFT |
| **C. WattWise Phase-Aware (`1500 MHz`)** ⭐ | **`+0.8%`** (virtually identical) | **`-37.4%` avg power** | Full boost for prefill, instant `<2 ms` lock for decode |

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
python wattwise_proxy.py --phase-bench --model llama3.1:8b --knee 1500

# 4. Run the 5-point core-clock efficiency sweep
python wattwise.py --sweep --model llama3.1:8b --batch 4 --max-tokens 256

# 5. Or launch the live web console (http://127.0.0.1:8080) or streaming proxy (:11435)
python wattwise.py
python wattwise_proxy.py --knee 1500
```

---

## Repository Layout
- `nvml_ctrl.py` — Zero-dependency `ctypes` wrapper for `nvml.dll` / `libnvidia-ml.so.1` (power, temp, SM clock, sub-ms lock/unlock).
- `wattwise_proxy.py` — Phase-aware HTTP streaming proxy (`:11435` → Ollama `:11434`), `/wattwise/stats`, and `--phase-bench` 3-way RAG harness.
- `wattwise.py` — Single-file local web dashboard (`:8080`) with live telemetry, power-cap & core-clock sliders, and `--sweep` CLI.
- `ONE_PAGER.md` — Technical partner & OEM benchmark brief.

---

## On-Premise Appliance & OEM Licensing

WattWise is licensed under the **PolyForm Noncommercial License 1.0.0** (free for personal, research, academic, and noncommercial evaluation).

For **commercial deployment, MSP resale, turnkey on-premise AI appliances, or server OEM integration**, commercial licenses and custom multi-GPU fleet controllers are available:

- **Commercial & OEM Inquiries:** `licensing@wattwise.example.com`
