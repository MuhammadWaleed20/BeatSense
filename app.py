import os
import tempfile
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ppg_engine import analyze_signal, analyze_video

app = FastAPI(title="BeatSense - Heart Rate Detector")

app.mount("/static", StaticFiles(directory="static"), name="static")


class SignalPayload(BaseModel):
    red: list[float]
    fps: float
    cuff_sbp: float | None = None
    cuff_dbp: float | None = None
    bp_offset_sbp: float | None = None
    bp_offset_dbp: float | None = None


def _build_calibration(
    cuff_sbp: float | None = None,
    cuff_dbp: float | None = None,
    bp_offset_sbp: float | None = None,
    bp_offset_dbp: float | None = None,
) -> dict | None:
    if (
        cuff_sbp is None
        and cuff_dbp is None
        and bp_offset_sbp is None
        and bp_offset_dbp is None
    ):
        return None
    return {
        "cuff_sbp": cuff_sbp,
        "cuff_dbp": cuff_dbp,
        "offset_sbp": bp_offset_sbp,
        "offset_dbp": bp_offset_dbp,
    }


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/analyze-signal")
def analyze_live_signal(payload: SignalPayload):
    try:
        calibration = _build_calibration(
            cuff_sbp=payload.cuff_sbp,
            cuff_dbp=payload.cuff_dbp,
            bp_offset_sbp=payload.bp_offset_sbp,
            bp_offset_dbp=payload.bp_offset_dbp,
        )
        return analyze_signal(payload.red, payload.fps, calibration=calibration)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")


@app.post("/api/analyze-video")
async def analyze_uploaded_video(
    file: UploadFile = File(...),
    cuff_sbp: float | None = Form(default=None),
    cuff_dbp: float | None = Form(default=None),
    bp_offset_sbp: float | None = Form(default=None),
    bp_offset_dbp: float | None = Form(default=None),
):
    suffix = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
    tmp_path = None
    try:
        calibration = _build_calibration(
            cuff_sbp=cuff_sbp,
            cuff_dbp=cuff_dbp,
            bp_offset_sbp=bp_offset_sbp,
            bp_offset_dbp=bp_offset_dbp,
        )
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        return analyze_video(tmp_path, calibration=calibration)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not process video: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
