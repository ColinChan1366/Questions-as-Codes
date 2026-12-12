"""Benchmark JSONL and full-image or video loading for QCV."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
RELEASE_PRETRAINED_ROOT = Path(os.environ.get("QCV_PRETRAINED_ROOT", str(PACKAGE_ROOT / "pretrained_models")))
QCV_CALIBRATION_DIR = Path(
    os.environ.get("QCV_CALIBRATION_DIR", str(PACKAGE_ROOT / "calibration_weights" / "qcv"))
)

BACKBONE_MODEL_PATHS: Dict[str, str] = {
    "qwen25_vl_3b": str(RELEASE_PRETRAINED_ROOT / "Qwen2.5-VL-3B-Instruct"),
    "qwen25_vl_7b": str(RELEASE_PRETRAINED_ROOT / "Qwen2.5-VL-7B-Instruct"),
    "llava_ov_7b": str(RELEASE_PRETRAINED_ROOT / "LLaVA-OneVision-7B"),
    "internvl3_8b": str(RELEASE_PRETRAINED_ROOT / "InternVL3-8B"),
}


def load_video_frames(video_path: str, num_frames: int = 32) -> List[Image.Image]:
    """Uniformly sample RGB frames from a video file."""
    try:
        import decord
        vr = decord.VideoReader(video_path, num_threads=1)
        total = len(vr)
        if total <= 0:
            raise RuntimeError("empty video")
        idx = np.linspace(0, total - 1, num_frames, dtype=int)
        arr = vr.get_batch(idx).asnumpy()
        return [Image.fromarray(arr[i]).convert("RGB") for i in range(len(idx))]
    except Exception:
        import cv2
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames: List[Image.Image] = []
        if total > 0:
            idx = np.linspace(0, total - 1, num_frames, dtype=int)
            for fi in idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()
        if not frames:
            frames = [Image.new("RGB", (224, 224), (0, 0, 0))]
        while len(frames) < num_frames:
            frames.append(frames[-1])
        return frames[:num_frames]


def load_jsonl_samples(data_jsonl: str, split_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(data_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if split_filter is None or r.get("split") == split_filter:
                rows.append(r)
    return rows


def load_media_for_sample(row: Dict[str, Any], media_root: Path) -> Tuple[Any, bool]:
    media_rel = row.get("media_path", "")
    full_p = Path(media_rel) if os.path.isabs(media_rel) else (media_root / media_rel)
    if row.get("media_type") == "video":
        return load_video_frames(str(full_p), num_frames=32), True
    return Image.open(str(full_p)).convert("RGB"), False
