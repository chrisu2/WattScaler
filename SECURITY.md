# Security Policy

## Supported Versions
Only the latest release on `main` receives security updates and NVML driver compatibility patches.

## Security Architecture & Guarantees
- **Zero-PII / Air-Gapped by Design:** WattScaler operates strictly on `127.0.0.1` by default, makes zero outbound network calls, and never reads, logs, stores, or transmits prompts, completions, documents, or business data.
- **Zero External Dependencies:** Runs on Python 3 standard library + native NVIDIA NVML (`ctypes`) only, minimizing supply-chain attack surface.
- **Fail-Open Reliability:** If NVML encounters a driver or permission error, WattScaler unlocks GPU clocks cleanly and continues proxying inference traffic without dropping requests.
- **Opt-In Telemetry Only:** `--export-telemetry` generates a local, human-inspectable JSON file containing strictly anonymized hardware metrics (GPU SKU, clock knees, watts, thermals) and is never sent automatically.

## Reporting a Vulnerability
Please **do not** open public GitHub issues for security vulnerabilities.
Email **chris@wattscaler.com** with a description and reproduction steps. We acknowledge reports within 48 hours.

## Licensing & Authorized Use
This public repository is licensed under **PolyForm Noncommercial 1.0.0** for personal testing and evaluation only. Commercial, production, OEM, or multi-node deployments require a commercial license via **partners@wattscaler.com**.
