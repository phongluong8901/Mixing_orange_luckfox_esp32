import os
import shutil
import json
import urllib.request
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

import config
from core.camera import MultiSourceManager
from core.metrics import get_system_metrics
from core.pipeline import FSDPipeline
from ai.fsd_manager import FSDManager

source_mgr = None
ai_manager = None
pipeline = None


class ThresholdPayload(BaseModel):
    warn_m: float
    danger_m: float


class VideoUrlPayload(BaseModel):
    url: str


class SeekPayload(BaseModel):
    ratio: float


class SeekDeltaPayload(BaseModel):
    delta_s: float


class SpeedPayload(BaseModel):
    speed: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    global source_mgr, ai_manager, pipeline
    source_mgr = MultiSourceManager(
        esp32_host=config.ESP32_TCP_HOST,
        esp32_port=config.ESP32_TCP_PORT,
        default_source=config.DEFAULT_SOURCE,
    )
    if os.path.exists(config.SAMPLE_VIDEO_PATH):
        try:
            source_mgr.load_video(config.SAMPLE_VIDEO_PATH)
        except Exception as e:
            print(f"[APP] Khong nap duoc sample video: {e}")
    ai_manager = FSDManager(
        cix_depth_path=config.CIX_DEPTH_MODEL,
        cix_detect_path=config.CIX_DETECT_MODEL,
        conf_thres=config.DEFAULT_CONF_THRES,
        iou_thres=config.DEFAULT_IOU_THRES,
        input_size=config.INPUT_SIZE,
        depth_size=config.DEPTH_INPUT_SIZE,
        warn_dist_m=config.DEFAULT_WARN_DIST_M,
        danger_dist_m=config.DEFAULT_DANGER_DIST_M,
    )
    pipeline = FSDPipeline(source_mgr, ai_manager, jpeg_quality=config.JPEG_QUALITY).start()
    yield
    if pipeline:
        pipeline.stop()
    if source_mgr:
        source_mgr.stop()
    if ai_manager:
        ai_manager.close()


app = FastAPI(lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(
        os.path.join(config.BASE_DIR, "web", "index.html"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        pipeline.mjpeg_stream("rgb"),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/depth_feed")
def depth_feed():
    return StreamingResponse(
        pipeline.mjpeg_stream("depth"),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/source/{src}")
def set_source(src: str):
    s = src.upper()
    if s not in ("ESP32_TCP", "VIDEO", "SIM"):
        raise HTTPException(status_code=400, detail="Supported: ESP32_TCP | VIDEO | SIM")
    source_mgr.set_source(s)
    return source_mgr.get_status()


@app.post("/scale/{mode}")
def set_scale(mode: str):
    ai_manager.set_scale_mode(mode)
    return {
        "scale_mode": ai_manager.scale_mode,
        "warn_dist_m": ai_manager.warn_dist_m,
        "danger_dist_m": ai_manager.danger_dist_m,
    }


@app.post("/thresholds")
def set_thresholds(payload: ThresholdPayload):
    ai_manager.set_thresholds(payload.warn_m, payload.danger_m)
    return {"warn_dist_m": ai_manager.warn_dist_m, "danger_dist_m": ai_manager.danger_dist_m}


@app.post("/video/pause")
def toggle_video_pause():
    paused = source_mgr.toggle_pause()
    return {"paused": paused}


@app.post("/video/seek")
def seek_video(payload: SeekPayload):
    source_mgr.seek_video(payload.ratio)
    return {"ok": True, "ratio": payload.ratio}


@app.post("/video/seek_delta")
def seek_video_delta(payload: SeekDeltaPayload):
    source_mgr.seek_delta(payload.delta_s)
    return {"ok": True, "delta_s": payload.delta_s}


@app.post("/video/speed")
def set_video_speed(payload: SpeedPayload):
    source_mgr.set_speed(payload.speed)
    return {"ok": True, "speed": source_mgr.video.playback_speed}


@app.get("/pc_videos")
def list_pc_videos():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8090/list", timeout=1.2) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return {"files": []}


@app.post("/video_url")
def set_video_url(payload: VideoUrlPayload):
    url = payload.url.strip()
    if not url.startswith(("http://", "https://", "rtsp://")):
        raise HTTPException(status_code=400, detail="URL phai bat dau bang http://, https:// hoac rtsp://")
    try:
        source_mgr.load_video(url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Khong the mo stream URL: {e}")
    return {"ok": True, "url": url, **source_mgr.get_status()}


@app.post("/upload_video")
async def upload_video(file: UploadFile = File(...)):
    safe_name = os.path.basename(file.filename or "dashcam.mp4").replace(" ", "_")
    save_path = os.path.join(config.UPLOADS_DIR, safe_name)
    try:
        with open(save_path, "wb") as out:
            shutil.copyfileobj(file.file, out)
        source_mgr.load_video(save_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Khong the doc video: {e}")
    return {"ok": True, "video_name": safe_name, **source_mgr.get_status()}


@app.get("/telemetry")
def telemetry():
    return {
        **(ai_manager.get_telemetry() if ai_manager else {}),
        **(pipeline.get_stats() if pipeline else {}),
        **get_system_metrics(),
    }
