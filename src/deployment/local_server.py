"""Local-only E9 viewer. Start from the project root with python -m src.deployment.local_server."""
import argparse
import asyncio
import io
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, JpegImagePlugin, PngImagePlugin, WebPImagePlugin
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.risk.alert_risk import ROOT, WEIGHTS, load_detector, predict_frame
from src import runtime
from src.runtime import open_video, read_sample

WEB = ROOT / "src/web/ui"
EXAMPLES = ROOT / "data/val/images"
SAMPLES = ("AoF04430.jpg", "AoF05949.jpg", "AoF04442.jpg", "AoF02878.jpg")
MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 4096 * 4096
MAX_VIDEO_BYTES = 256 * 1024 * 1024
VIDEO_CHUNK = 1024 * 1024


def load_config(name):
    return runtime.load_config(name, ROOT / "reports" / name / "demo.json")


def decode(data):
    # Avoid Ultralytics' global Image.open fallback, which tries to install
    # a HEIF decoder when an unrelated file is malformed.
    if data.startswith(b"\xff\xd8\xff"):
        reader = JpegImagePlugin.JpegImageFile
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        reader = PngImagePlugin.PngImageFile
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        reader = WebPImagePlugin.WebPImageFile
    else:
        raise HTTPException(422, "Chọn ảnh JPEG, PNG hoặc WebP.")
    try:
        with reader(io.BytesIO(data)) as im:
            if im.width * im.height > MAX_PIXELS or getattr(im, "is_animated", False):
                raise HTTPException(422, "Chọn ảnh tĩnh tối đa 16 megapixel.")
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError
        return frame
    except (OSError, ValueError, SyntaxError, cv2.error, Image.DecompressionBombError):
        raise HTTPException(422, "Không đọc được ảnh. Hãy thử JPEG, PNG hoặc WebP.") from None


class Detector:
    def __init__(self, device):
        self.device = device
        self.image = load_config("e8")
        self.box = load_config("e7b")
        runtime.check_weights(WEIGHTS)
        self.net = None
        self.lock = Lock()

    def analyze(self, data):
        frame = decode(data)
        with self.lock:
            if self.net is None:
                import torch
                if self.device == "cpu":
                    torch.set_num_threads(min(2, torch.get_num_threads()))
                self.net = load_detector(WEIGHTS, self.device)
            start = perf_counter()
            result = predict_frame(frame, self.net, self.image, .9, self.device, self.box)
            result["elapsed_ms"] = round((perf_counter() - start) * 1000, 1)
        result.update(width=frame.shape[1], height=frame.shape[0], detector="YOLO11n Beta EDL")
        return result


def same_origin(request):
    return request.headers.get("origin") == "http://" + request.headers.get("host", "")


def project_videos():
    return {p.name: p for p in ROOT.iterdir() if p.suffix.lower() in (".mp4", ".webm")
            and p.is_file() and not p.is_symlink()}


async def video_source(ws, directory):
    """Resolve an allowlisted clip or receive a local file with bounded memory."""
    source = await asyncio.wait_for(ws.receive_json(), 30)
    if not isinstance(source, dict):
        raise ValueError
    if "project" in source:
        path = project_videos().get(str(source["project"]))
        if path is None:
            raise ValueError
        return path
    size = source.get("bytes")
    if type(size) is not int or not 0 < size <= MAX_VIDEO_BYTES:
        raise ValueError
    path = Path(directory) / "clip.bin"
    with path.open("wb") as out:
        while size:
            await ws.send_json({"read": min(size, VIDEO_CHUNK)})
            chunk = await asyncio.wait_for(ws.receive_bytes(), 30)
            if len(chunk) != min(size, VIDEO_CHUNK):
                raise ValueError
            out.write(chunk)
            size -= len(chunk)
    return path


def sample_video(cap, index):
    frame = read_sample(cap, index)
    ok, encoded = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError
    return encoded.tobytes()


def create_app(detector):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    rtsp = os.environ.get("E9_RTSP_URL", "")
    if not rtsp.startswith("rtsp://"):
        rtsp = ""
    camera_lock = asyncio.Lock()
    video_lock = asyncio.Lock()
    busy = asyncio.Lock()
    # Keep the four handoff images separate from the evaluation split.
    examples = EXAMPLES if EXAMPLES.is_dir() else ROOT / "runs/e16/samples"
    samples = [name for name in SAMPLES if (examples / name).is_file()]

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.method == "POST" and not same_origin(request):
            return PlainTextResponse("Local requests only", status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; media-src blob: 'self'; "
            "connect-src 'self' ws://127.0.0.1:* ws://localhost:*; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.get("/api/info")
    def info():
        return dict(device=detector.device, samples=samples, rtsp=bool(rtsp),
                    videos=sorted(project_videos()), video_limit=MAX_VIDEO_BYTES,
                    threshold=detector.image["thresholds"]["0.9"])

    @app.get("/api/sample/{name}")
    def sample(name: str):
        if name not in samples:
            raise HTTPException(404)
        return FileResponse(examples / name)

    @app.get("/api/clip/{name}")
    def clip(name: str, request: Request):
        if request.headers.get("sec-fetch-site", "same-origin") != "same-origin":
            raise HTTPException(403)
        path = project_videos().get(name)
        if path is None:
            raise HTTPException(404)
        return FileResponse(path, media_type="video/" + path.suffix[1:].lower(),
                            headers={"Cross-Origin-Resource-Policy": "same-origin"})

    @app.post("/api/predict")
    async def predict(request: Request):
        if busy.locked():
            raise HTTPException(429, "Mô hình đang xử lý ảnh khác. Hãy thử lại.")
        async with busy:
            data = bytearray()
            async for chunk in request.stream():
                if len(data) + len(chunk) > MAX_BYTES:
                    raise HTTPException(413, "Ảnh vượt giới hạn 16 MB.")
                data.extend(chunk)
            return await run_in_threadpool(detector.analyze, data)

    @app.websocket("/api/video")
    async def video(ws: WebSocket):
        if not same_origin(ws) or video_lock.locked():
            await ws.close()
            return
        async with video_lock:
            await ws.accept()
            with TemporaryDirectory(prefix="e9-") as folder:
                cap = cv2.VideoCapture()
                try:
                    path = await video_source(ws, folder)
                    fps, count = await run_in_threadpool(open_video, cap, path)
                    duration = count / fps
                    await ws.send_json({"duration": duration})
                    for second in range(math.ceil(duration)):
                        if await asyncio.wait_for(ws.receive_text(), 120) != "next":
                            break
                        index = min(round(second * fps), count - 1)
                        await ws.send_bytes(await run_in_threadpool(sample_video, cap, index))
                    await ws.close()
                except WebSocketDisconnect:
                    pass
                except (KeyError, ValueError, OSError, cv2.error, asyncio.TimeoutError):
                    await ws.close(code=1003)
                finally:
                    cap.release()

    @app.websocket("/api/camera")
    async def camera(ws: WebSocket):
        if not rtsp or not same_origin(ws) or camera_lock.locked():
            await ws.close()
            return
        async with camera_lock:
            await ws.accept()
            capture = cv2.VideoCapture()
            try:
                opened = await run_in_threadpool(
                    capture.open, rtsp, cv2.CAP_FFMPEG,
                    [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
                if not opened:
                    await ws.close(code=1011)
                    return
                # Drain the camera continuously, publish at most one snapshot per second.
                last = -float("inf")
                while True:
                    ok, frame = await run_in_threadpool(capture.read)
                    if not ok:
                        await ws.close(code=1011)
                        return
                    if perf_counter() - last >= 1:
                        ok, jpg = cv2.imencode(".jpg", frame)
                        if not ok:
                            break
                        await ws.send_bytes(jpg.tobytes())
                        last = perf_counter()
            except (WebSocketDisconnect, OSError, cv2.error):
                pass
            finally:
                await run_in_threadpool(capture.release)

    app.mount("/", StaticFiles(directory=WEB, html=True), name="demo")
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--check", action="store_true", help="Check the three locked artifacts only")
    args = parser.parse_args()
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    try:
        detector = Detector(args.device)
    except (OSError, ValueError) as exc:
        parser.error(f"{exc} (docs/deployment/local.md)")
    if args.check:
        print("OK - E1 Beta / E8 / E7b")
        return
    uvicorn.run(create_app(detector), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
