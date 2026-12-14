import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

import config
from core.camera import USBCamera, ESP32TCPCamera
from core.metrics import get_system_metrics
from core.pipeline import VisionPipeline
from ai.manager import DepthAIManager

cam = None
ai_manager = None
pipeline = None


class ProbePayload(BaseModel):
    x: float
    y: float


class CalibPayload(BaseModel):
    dist_cm: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    global cam, ai_manager, pipeline
    if config.CAMERA_SOURCE.upper() == "ESP32_TCP":
        cam = ESP32TCPCamera(
            host=config.ESP32_TCP_HOST,
            port=config.ESP32_TCP_PORT,
        ).start()
    else:
        cam = USBCamera(
            device_id=config.CAMERA_DEVICE_ID,
            width=config.CAMERA_WIDTH,
            height=config.CAMERA_HEIGHT,
            fps=config.CAMERA_FPS,
        ).start()

    ai_manager = DepthAIManager(
        cix_depth_path=config.CIX_DEPTH_MODEL,
        cix_detect_path=config.CIX_DETECT_MODEL,
        calib_file=config.CALIB_FILE,
        conf_thres=config.DEFAULT_CONF_THRES,
        iou_thres=config.DEFAULT_IOU_THRES,
        input_size=config.INPUT_SIZE,
        depth_size=config.DEPTH_INPUT_SIZE,
        mode=config.DEFAULT_MODE,
        view=config.DEFAULT_VIEW,
        colormap=config.DEFAULT_COLORMAP,
        warn_cm=config.DEFAULT_WARN_CM,
    )
    pipeline = VisionPipeline(cam, ai_manager, jpeg_quality=config.JPEG_QUALITY).start()
    yield
    if pipeline:
        pipeline.stop()
    if cam:
        cam.stop()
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
        pipeline.mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/mode/{mode}")
def set_mode(mode: str):
    m = mode.upper()
    if m not in DepthAIManager.SUPPORTED_MODES:
        raise HTTPException(status_code=400, detail=f"Supported: {DepthAIManager.SUPPORTED_MODES}")
    ai_manager.load_mode(m)
    return {"mode": ai_manager.mode}


@app.post("/view/{view}")
def set_view(view: str):
    v = view.upper()
    if v not in DepthAIManager.SUPPORTED_VIEWS:
        raise HTTPException(status_code=400, detail=f"Supported: {DepthAIManager.SUPPORTED_VIEWS}")
    ai_manager.set_view(v)
    return {"view": ai_manager.view}


@app.post("/colormap/{cmap}")
def set_colormap(cmap: str):
    c = cmap.upper()
    if c not in DepthAIManager.SUPPORTED_COLORMAPS:
        raise HTTPException(status_code=400, detail=f"Supported: {DepthAIManager.SUPPORTED_COLORMAPS}")
    ai_manager.set_colormap(c)
    return {"colormap": ai_manager.colormap}


@app.post("/probe")
def set_probe(payload: ProbePayload):
    ai_manager.set_probe(payload.x, payload.y)
    return {"nx": ai_manager.probe_nx, "ny": ai_manager.probe_ny}


@app.post("/warn/{cm}")
def set_warn(cm: float):
    ai_manager.set_warn_cm(cm)
    return {"warn_cm": ai_manager.warn_cm}


@app.post("/conf/{val}")
def set_conf(val: float):
    ai_manager.set_conf(val)
    return {"conf_thres": ai_manager.conf_thres}


@app.post("/calib/add")
def add_calib(payload: CalibPayload):
    try:
        calib = ai_manager.add_calib_point(payload.dist_cm)
        return {"ok": True, "calibration": calib}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/calib/clear")
def clear_calib():
    calib = ai_manager.clear_calib()
    return {"ok": True, "calibration": calib}


@app.get("/stats")
def stats():
    return {
        **(ai_manager.get_metrics() if ai_manager else {}),
        **(pipeline.get_stats() if pipeline else {}),
        **get_system_metrics(),
    }
