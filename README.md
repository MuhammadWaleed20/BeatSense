# BeatSense — Heart Rate Detector (PPG)

A simple, mobile-friendly **Heart Rate Detector** that measures BPM using a smartphone rear camera and flashlight via **Photoplethysmography (PPG)**, **OpenCV**, and **SciPy**.

## Features
- **Live Camera Scan:** Rear camera preview (auto-flashlight on Android Chrome) with real-time Red, Green, and Blue pulse waves.
- **Video Upload:** Analyze any 20–30s finger video (`.mp4` / `.mov`) — ideal for iPhone Safari or desktop browsers.
- **Motion-Robust Engine:** Butterworth bandpass filtering (`0.85–3.5 Hz`), robust MAD spike clipping, median IBI peak detection (up to `180 BPM`), and Welch PSD frequency cross-check.

### Verified Test Results
- **Resting:** `74.9 BPM` (`75.0` Peaks vs `74.8` FFT — `0.2 BPM` diff, High Confidence)
- **Post-Cardio:** `102.5 BPM` (`102.9` Peaks vs `102.0` Welch PSD — `0.9 BPM` diff, High Confidence)

## Run Locally
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
uvicorn app:app --reload
```
Open `http://127.0.0.1:8000`.

## Deploy on Render
- **Runtime:** Python 3
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`

> **Disclaimer:** Educational Computer Vision & Signal Processing project — not a medical device.
