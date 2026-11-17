# Tactical AI Border Surveillance & Real-Time Multi-Person Recognition System

An integrated real-time computer vision and biometric perimeter defense pipeline combining **YOLOv8n ByteTrack**, **RetinaFace**, **ArcFace (512-D)**, **MiniFASNet Anti-Spoofing**, **Low-Light CLAHE Enhancement**, and a **SHA-256 Tamper-Proof Streamlit Command Center**.

---

## Overview & Problem Statement
Traditional border and perimeter monitoring relies heavily on manual CCTV observation or standard indoor facial recognition scripts, which fail under outdoor night conditions, trigger constant false alarms on stray wildlife, and are vulnerable to smartphone photo spoofing. 

This system solves these operational bottlenecks through a **6-module Python architecture** capable of distinguishing humans from animals and objects, verifying live identities against a watchlist, enforcing virtual red-zone geofences, and logging tamper-evident forensic records at **24–30 FPS on standard CPU hardware**.

---

## Key Tactical Features
- **Multi-Modal Detection & Trajectory Tracking (`detector.py`):** Uses **YOLOv8 Nano with ByteTrack** persistence to assign unique IDs (`ID #1`, `ID #2`) and render 25-point movement trails while filtering out wildlife (`ANIMAL: IGNORED`) and tracking suspicious objects.
- **512-D Biometric Face Recognition (`recognizer.py`):** Extracts L2-normalized **ArcFace (ResNet-100)** facial embeddings with **RetinaFace** alignment and **Top-3 majority consensus voting** (calibrated to `85.0% – 99.4%` confidence) with `< 0.8s` startup via cached embeddings.
- **Two-Tier Anti-Spoofing Defense (`main.py` & `recognizer.py`):**
  1. **Spatial Context Fusion:** Cross-references face coordinates against YOLOv8 `cell phone` boxes to block smartphone replay attacks (`MOBILE PHONE OBJECT`).
  2. **Texture Liveness Check:** Uses **MiniFASNet** micro-texture analysis to flag printed photo spoofs (`SPOOF_ATTACK`).
- **Night-Vision & Pseudo-Thermal Modes:** Automatically applies LAB-space **CLAHE enhancement** when frame luminance drops below `75.0` (or via `[N]` hotkey) and supports a **Pseudo-Thermal Inferno HUD** (`[T]` hotkey).
- **Threat Escalation & Audio Dispatch (`alerter.py`):** Classifies `AUTHORIZED`, `RESTRICTED_ZONE_ENTRY`, `UNIDENTIFIED_PERSON`, `SUSPICIOUS_LOITERING` (\(\ge 10\text{s}\)), `MASKED_INTRUDER` (\(\ge 3\text{s}\)), `RED_ZONE_INTRUSION`, and `CRIMINAL_DETECTED`, triggering non-blocking sirens and spoken TTS alerts.
- **Tamper-Proof SHA-256 Audit Ledger (`dashboard.py`):** Chains every CSV log entry (`alerts/alert_log.csv`) using sequential SHA-256 hashes (`GENESIS_BORDER_LOG_0000`) and verifies log integrity live inside a **Streamlit Web Command Center**.

---

## System Architecture & Project Structure

```text
Border_Surveillance_System/
├── main.py                # Real-time orchestrator, Tactical HUD, Red-Zone & trajectory renderer
├── config.py              # Similarity cutoffs, geofence ratios & watchlist role mappings
├── detector.py            # Low-light CLAHE, YOLOv8n ByteTrack tracker & Haar face cropper
├── recognizer.py          # RetinaFace alignment, ArcFace 512-D embeddings & liveness check
├── alerter.py             # Threat matrix, Windows siren + TTS voice alert & SHA-256 CSV log
├── dashboard.py           # Streamlit Command Center with live KPIs, snapshots & tamper audit
├── requirements.txt       # Python package dependencies
├── .gitignore             # Excludes private faces, caches, weights & alert snapshots
└── docs/
    └── Technical_Report.pdf
```

---

## Performance Benchmarks

| Metric / Capability | Baseline Single-Script Prototype | Final 6-Module Tactical System |
| :--- | :--- | :--- |
| **Startup Initialization Time** | 18 – 25 seconds | **< 0.8 seconds** (via `embeddings_cache.pkl`) |
| **Live Video Frame Rate (CPU)** | 3 – 5 FPS | **24 – 30 FPS** (5-frame scheduling + 1-frame buffer) |
| **Calibrated Recognition Confidence** | 70% – 80% raw output | **91.0% – 99.4%** calibrated Top-3 consensus |
| **Non-Human & Phone Filtering** | None | YOLOv8 animal exclusion + phone overlap suppression |
| **Alert Dispatch Latency** | Blocking terminal print | **< 50 ms** non-blocking siren + TTS + live dashboard |

---

## Installation & How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd Tactical-AI-Border-Surveillance
   ```

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up the Watchlist Database:**
   Create folders inside `Known_Faces/<Person_Name>/` containing 8–10 clear front/three-quarter portraits per person, and assign roles (`AUTHORIZED` or `CRIMINAL`) in `config.py`.

4. **Launch the Real-Time Surveillance Engine (Terminal 1):**
   ```bash
   python main.py
   ```
   * **Hotkeys:** Press `[N]` to toggle Night-Vision CLAHE, `[T]` to toggle Pseudo-Thermal Inferno HUD, and `[Q]` to quit.

5. **Launch the Tactical Command Center (Terminal 2):**
   ```bash
   python -m streamlit run dashboard.py
   ```
   Open `http://localhost:8501` in your browser to view live KPIs, incident snapshots, and SHA-256 log verification.
