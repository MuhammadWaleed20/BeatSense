# PulseLens — Smartphone Camera Heart Rate Detector (PPG)

Measure heart rate (BPM) using a smartphone rear camera and flashlight via **Photoplethysmography (PPG)**, Computer Vision (**OpenCV**), and Signal Processing (**SciPy**).

## How It Works
1. **RGB Signal Extraction:** Resting a fingertip lightly over the rear camera and flashlight captures subtle frame-by-frame brightness dips as blood pulses through fingertip capillaries.
2. **Bandpass Filtering (0.7–3.5 Hz):** A 3rd-order Butterworth bandpass filter removes slow hand-movement drift and high-frequency sensor noise, isolating the human pulse band (42–210 BPM).
3. **Dual-Method BPM Estimation:**
   - **Time Domain:** Median Inter-Beat Interval (IBI) from peak detection (`scipy.signal.find_peaks`).
   - **Frequency Domain:** Dominant peak in the Hann-windowed FFT spectrum.
   - **Confidence Check:** Compares both methods (`High` confidence when within 3.0 BPM).

### Verified Sample Result (30s Smartphone Recording)
- **Peak Detection BPM:** `75.0 BPM`
- **FFT Spectrum BPM:** `74.8 BPM`
- **Agreement:** `0.2 BPM` (**High Confidence**) → **Final: `74.9 BPM`**

## Project Files
- `heart_rate_detector.ipynb` — Step-by-step Google Colab research & visualization notebook
- `ppg_engine.py` — Reusable Butterworth bandpass, peak detection, and FFT engine
- `app.py` — FastAPI backend (`/api/analyze-signal` for live camera, `/api/analyze-video` for uploads)
- `static/index.html` — Mobile-first live camera + real-time Red/Green/Blue pulse wave UI
- `requirements.txt` & `render.yaml` — Render cloud deployment configuration

## Run Locally
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app:app --reload
```
Open `http://127.0.0.1:8000` in your browser.

## Deploy on Render
1. Push all files to your GitHub repository.
2. On [Render](https://render.com), click **New → Web Service** and connect your repo.
3. Use:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. Open the live HTTPS URL on your phone to test **Live Camera Scan** (Android Chrome supports automatic rear flashlight; iPhone Safari users can use the **Upload Finger Video** tab).

> **Disclaimer:** This is an educational Computer Vision and Signal Processing project — not a medical device. Do not use it for clinical diagnosis.
