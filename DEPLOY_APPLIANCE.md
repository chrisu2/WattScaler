# Deploying WattScaler as a 24/7 On-Premise AI Appliance

Turn any Windows or Linux workstation/server with NVIDIA GPUs into a power-capped, quiet, circuit-safe local AI appliance in **10 minutes**—with zero changes to Ollama, Open WebUI, vLLM, or your internal apps.

---

## 1. Three Hardware Blueprints (Real RTX 5070 Math)

A standard North American **15A / 120V circuit** has a **1,440 W** safe continuous load (80% NEC rule). A **20A / 120V circuit** has a **1,920 W** safe continuous load.

Using our verified RTX 5070 numbers (**Stock:** `210.7 W` RAG / `250 W` TDP vs. **WattScaler Phase-Aware:** `131.8 W` RAG / `92.3 W` decode):

| Blueprint | Hardware | Est. Direct HW Cost (Late 2026 Pass-Through) | Stock Peak Draw (incl. ~150 W host) | WattScaler Active Draw | Circuit Fit | Ideal Use Case |
|---|---|---:|---:|---:|---|---|
| **0. Existing GPU Retrofit** | Existing NVIDIA GPUs (RTX / L40S / H100) | **$0 HW Capex** | Varies | **-37% to -50% active GPU W** | Instant headroom | Immediate power, heat & noise reduction |
| **1. Clinic / Office Quiet Box** | 1× RTX 5070 / 5070 Ti, 32–64 GB DDR5 | **$2,500 – $4,500** | ~400 W | **~240–280 W** | Fits on shared 15A office circuit | HIPAA-local dictation, EMR summaries |
| **2. Warehouse Edge Node** | 2× RTX 5090 or 2× L40S, 128 GB RAM | **$18,000 – $28,000** | ~750–900 W | **~450–580 W** | Fits cleanly on a single 15A circuit | Shift log RAG, vision/OCR, WMS alerts |
| **3. Enterprise Dept Server** | 4× L40S, 256–512 GB ECC DDR5 | **$50,000 – $70,000** | ~1,350–1,550 W | **~850–1,050 W** | Fits comfortably on 15A/20A rack | Multi-team local LLM, 70B models |

*All new hardware is procured directly from Dell/Supermicro/distributors (pass-through); see [CLIENT_INTAKE_AND_SOW.md](CLIENT_INTAKE_AND_SOW.md) for intake and SOW terms.*

---

## 2. 10-Minute Local AI Setup

### Step 1: Install Ollama & Pull Your Model
```powershell
# Windows (PowerShell)
winget install Ollama.Ollama
ollama pull llama3.1:8b
```

### Step 2: Auto-Calibrate Your GPU's Efficiency Knee
Run once from an **Administrator PowerShell** (Windows) or `sudo` (Linux). WattScaler detects your GPU's NVML clock range, sweeps candidate clocks against Ollama, and writes `wattscaler_profile.json`:
```powershell
python F:\wattscaler\wattscaler_proxy.py --calibrate --model llama3.1:8b
```

### Step 3: Start the Phase-Aware Streaming Proxy
```powershell
python F:\wattscaler\wattscaler_proxy.py
```
- Proxy listens on: `http://127.0.0.1:11435/v1` (auto-loads `wattscaler_profile.json` and runs the 78°C thermal watchdog).
- Live JSON stats: `http://127.0.0.1:11435/wattscaler/stats`
- Prometheus metrics: `http://127.0.0.1:11435/metrics`

### Step 4: Point Open WebUI (or Any OpenAI-Compatible App) to `:11435`
Set your OpenAI-compatible base URL in **Open WebUI**, **Continue**, **n8n**, or your ERP/EMR/camera pipeline to:
```text
OPENAI_API_BASE_URL=http://127.0.0.1:11435/v1
OPENAI_API_KEY=local-wattscaler
```
Every request now automatically gets **full boost clocks during prefill** and **sub-2ms efficiency-knee clock locking during decode**.

---

## 3. Running 24/7 as a Background Service

### Windows (Task Scheduler — Built-In, Zero Dependencies)
Run in an **Administrator PowerShell** to start WattScaler automatically at boot with elevated NVML permissions:
```powershell
$action  = New-ScheduledTaskAction -Execute "python.exe" -Argument "F:\wattscaler\wattscaler_proxy.py --max-temp 78"
$trigger = New-ScheduledTaskTrigger -AtStartup
$principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName "WattScalerProxy" -Action $action -Trigger $trigger -Principal $principal -Force
Start-ScheduledTask -TaskName "WattScalerProxy"
```
*(Alternatively, wrap `python.exe F:\wattscaler\wattscaler_proxy.py` with [NSSM](https://nssm.cc) if you prefer a classic Windows Service with log rotation.)*

### Linux (`systemd` Unit File)
Save as `/etc/systemd/system/wattscaler-proxy.service`:
```ini
[Unit]
Description=WattScaler Phase-Aware NVML Streaming Proxy
After=network.target ollama.service

[Service]
Type=simple
User=root
WorkingDirectory=/opt/wattscaler
ExecStart=/usr/bin/python3 /opt/wattscaler/wattscaler_proxy.py --max-temp 78
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```
Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now wattscaler-proxy
curl http://127.0.0.1:11435/metrics
```
