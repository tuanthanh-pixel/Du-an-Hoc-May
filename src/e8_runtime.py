"""Locked E8 artifacts and the video sampling shared by the E9 viewer and E10."""
import hashlib
import json
import math

import cv2

from src.alert_risk import ROOT

# Exact E8 artifacts. Check the trusted local checkpoint before torch.load.
WEIGHTS_HASH = "688517425406920ca63783b295370f6a501f236d68453a6b4bc826a643e6c136"
CONFIG_HASHES = {
    "e8": "eecb59df796be3c5f3c3cd8d20edf509a53791519906a3096fa74255bef2be56",
    "e7b": "8ddd3bb187fc84dc1a75d61d0b7f6bcaa606ec73b0dd90b732a494ffd1d5f218",
}


def load_config(name, path=None):
    path = path or ROOT / "reports" / name / "demo.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != CONFIG_HASHES[name]:
        raise ValueError(f"Sai cấu hình đã khóa tại {path}")
    return config


def check_weights(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS_HASH:
        raise ValueError(f"Sai checkpoint E1 Beta tại {path}")


def open_video(cap, path):
    # Reject playlists and non-video data before passing local files to FFmpeg.
    with path.open("rb") as f:
        header = f.read(12)
    if header[4:8] != b"ftyp" and header[:4] != b"\x1a\x45\xdf\xa3":
        raise ValueError
    params = [cv2.CAP_PROP_N_THREADS, 2] if hasattr(cv2, "CAP_PROP_N_THREADS") else []
    if not cap.open(str(path), cv2.CAP_FFMPEG, params):
        raise ValueError
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if not 0 < fps <= 1000 or not math.isfinite(count) or count <= 0:
        raise ValueError
    return fps, int(count)


def read_sample(cap, index):
    # Decode sequentially between samples. Repeated seeks on a 4K long-GOP
    # video can decode the same frames many times.
    while int(cap.get(cv2.CAP_PROP_POS_FRAMES)) < index:
        if not cap.grab():
            raise ValueError
    ok, frame = cap.read()
    if not ok:
        raise ValueError
    height, width = frame.shape[:2]
    ratio = min(1., 1280 / max(height, width))
    if ratio < 1:
        frame = cv2.resize(frame, (max(1, round(width*ratio)), max(1, round(height*ratio))),
                           interpolation=cv2.INTER_AREA)
    return frame
