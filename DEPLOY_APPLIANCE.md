# Deploying WattWise as a 24/7 On-Premise AI Appliance

Turn any Windows or Linux workstation/server with NVIDIA GPUs into a power-capped, quiet, circuit-safe local AI appliance in **10 minutes**—with zero changes to Ollama, Open WebUI, vLLM, or your internal apps.

---

## 1. Three Hardware Blueprints (Real RTX 5070 Math)

A standard North American **15A / 120V circuit** has a **1,440 W** safe continuous load (80% NEC rule). A **20A / 120V circuit** has a **1,920 W** safe continuous load.

Using our verified RTX 5070 numbers (**Stock:** `210.7 W` RAG / `250 W` TDP vs. **WattWise Phase-Aware:** `131.8 W` RAG / `92.3 W` decode):

| Blueprint | Hardware | Stock Peak Draw (incl. ~150 W host) | WattWise Active Draw | Circuit Fit | Ideal Use Case |
|---|---|---:|---:|---|---|
| **1. Clinic / Office Quiet Box** | 1× RTX 5070 (12 GB) + mini-tower | ~400 W | **~240–280 W** | Fits on shared 15A office circuit with PCs & printers | HIPAA-local dictation, EMR summaries, quiet patient areas |
| **2. Warehouse Dual-GPU Edge Box** | 2× RTX 5070 (24 GB total) + workstation | ~650 W | **~335–415 W** | Fits cleanly on a single 15A circuit alongside barcode/WMS gear | Shift log RAG, vision/OCR, cold-chain anomaly alerts |
| **3. Department 4-GPU Server** | 4× RTX 5070 (48 GB total) + 2U/4U chassis | ~1,150–1,200 W (tripping risk with spikes) | **~520–680 W** | **2× servers** fit on a single 15A circuit (or 4U rack on 20A) | Multi-team local LLM, private code/doc assistant |

---

## 2. 10-Minute Local AI Setup

### Step 1: Install Ollama & Pull Your Model
```powershell
# Windows (PowerShell)
winget install Ollama.Ollama
ollama pull llama3.1:8b
```

### Step 2: Auto-Calibrate Your GPU's Efficiency Knee
Run once from an **Administrator PowerShell** (Windows) or `sudo` (Linux). WattWise detects your GPU's NVML clock range, sweeps candidate clocks against Ollama, and writes `wattwise_profile.json`:
```powershell
python F:\wattwise\wattwise_proxy.py --calibrate --model llama3.1:8b
```

### Step 3: Start the Phase-Aware Streaming Proxy
```powershell
python F:\wattwise\wattwise_proxy.py
```
- Proxy listens on: `http://127.0.0.1:11435/v1` (auto-loads `wattwise_profile.json` and runs the 78°C thermal watchdog).
- Live JSON stats: `http://127.0.0.1:11435/wattwise/stats`
- Prometheus metrics: `http://127.0.0.1:11435/metrics`

### Step 4: Point Open WebUI (or Any OpenAI-Compatible App) to `:11435`
Set your OpenAI-compatible base URL in **Open WebUI**, **Continue**, **n8n**, or your ERP/EMR/camera pipeline to:
```text
OPENAI_API_BASE_URL=http://127.0.0.1:11435/v1
OPENAI_API_KEY=local-wattwise
```
Every request now automatically gets **full boost clocks during prefill** and **sub-2ms efficiency-knee clock locking during decode**.

---

## 3. Running 24/7 as a Background Service

### Windows (Task Scheduler — Built-In, Zero Dependencies)
Run in an **Administrator PowerShell** to start WattWise automatically at boot with elevated NVML permissions:
```powershell
$action  = New-ScheduledTaskAction -Execute "python.exe" -Argument "F:\wattwise\wattwise_proxy.py --max-temp 78"
$trigger = New-ScheduledTaskTrigger -AtStartup
$principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName "WattWiseProxy" -Action $action -Trigger $trigger -Principal $principal -Force
Start-ScheduledTask -TaskName "WattWiseProxy"
```
*(Alternatively, wrap `python.exe F:\wattwise\wattwise_proxy.py` with [NSSM](https://nssm.cc) if you prefer a classic Windows Service with log rotation.)*

### Linux (`systemd` Unit File)
Save as `/etc/systemd/system/wattwise-proxy.service`:
```ini
[Unit]
Description=WattWise Phase-Aware NVML Streaming Proxy
After=network.target ollama.service

[Service]
Type=simple
User=root
WorkingDirectory=/opt/wattwise
ExecStart=/usr/bin/python3 /opt/wattwise/wattwise_proxy.py --max-temp 78
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```
Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now wattwise-proxy
curl http://127.0.0.1:11435/metrics
```
