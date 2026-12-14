import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse

import config
from core.camera import USBCamera, ESP32TCPCamera
from core.metrics import get_system_metrics
from core.pipeline import VisionPipeline
from ai.manager import AIManager

cam = None
ai_manager = None
pipeline = None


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
    ai_manager = AIManager(
        onnx_detect_path=config.ONNX_DETECT_MODEL,
        cix_detect_path=config.CIX_DETECT_MODEL,
        cix_pose_path=config.CIX_POSE_MODEL,
        cix_seg_path=config.CIX_HUMAN_SEG_MODEL,
        cix_depth_path=config.CIX_DEPTH_MODEL,
        conf_thres=config.DEFAULT_CONF_THRES,
        iou_thres=config.DEFAULT_IOU_THRES,
        input_size=config.INPUT_SIZE,
        seg_size=config.HUMAN_SEG_SIZE,
        depth_size=config.DEPTH_INPUT_SIZE,
        mode=config.DEFAULT_MODE,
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
    return FileResponse(os.path.join(config.BASE_DIR, "web", "index.html"))


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        pipeline.mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/mode/{mode}")
def set_mode(mode: str):
    if mode.upper() not in AIManager.SUPPORTED_MODES:
        return {"error": f"Invalid mode. Supported: {AIManager.SUPPORTED_MODES}"}
    ai_manager.load_mode(mode.upper())
    return {"mode": ai_manager.mode, "providers": ai_manager.active_providers}


@app.post("/conf/{val}")
def set_conf(val: float):
    if ai_manager:
        ai_manager.set_conf(val)
        return {"conf_thres": ai_manager.conf_thres}
    return {"error": "AI manager not ready"}


@app.get("/stats")
def stats():
    return {
        **(ai_manager.get_metrics() if ai_manager else {}),
        **(pipeline.get_stats() if pipeline else {}),
        **get_system_metrics(),
    }
