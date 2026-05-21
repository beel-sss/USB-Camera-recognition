"""图像采集：USB 摄像头预览与拍照。"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np


def _open_video_capture(device_index: int) -> cv2.VideoCapture:
    if sys.platform == "win32":
        return cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
    return cv2.VideoCapture(device_index)


@dataclass(frozen=True)
class CameraProbeResult:
    index: int
    frame_width: int
    frame_height: int

    def label(self) -> str:
        return f"{self.index} — {self.frame_width}×{self.frame_height}"


def probe_camera_index(
    index: int,
    width: int,
    height: int,
    max_read_attempts: int = 20,
) -> Optional[CameraProbeResult]:
    """尝试打开指定索引并读到一帧；成功则返回实际分辨率，否则 None。"""
    cap = _open_video_capture(index)
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        for _ in range(max_read_attempts):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                fh, fw = frame.shape[:2]
                return CameraProbeResult(index=index, frame_width=int(fw), frame_height=int(fh))
            time.sleep(0.04)
        return None
    finally:
        cap.release()


def enumerate_cameras(
    max_index: int,
    width: int,
    height: int,
) -> List[CameraProbeResult]:
    """依次探测 0 .. max_index-1，返回可用的摄像头列表（可能较慢）。"""
    found: List[CameraProbeResult] = []
    for i in range(max(0, int(max_index))):
        info = probe_camera_index(i, width, height)
        if info is not None:
            found.append(info)
    return found


class CameraCapture:
    def __init__(
        self,
        device_index: int = 0,
        width: int = 1280,
        height: int = 720,
    ):
        self.device_index = device_index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._last_frame: Optional[np.ndarray] = None

    def open(self) -> bool:
        self._cap = _open_video_capture(self.device_index)
        if not self._cap or not self._cap.isOpened():
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return True

    def release(self) -> None:
        if self._cap:
            self._cap.release()
            self._cap = None

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._cap:
            return False, None
        ok, frame = self._cap.read()
        if ok and frame is not None:
            with self._lock:
                self._last_frame = frame.copy()
        return ok, frame

    def snapshot(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._last_frame is None:
                return None
            return self._last_frame.copy()

    def save_snapshot(self, directory: Path, prefix: str = "cap") -> Optional[Path]:
        directory.mkdir(parents=True, exist_ok=True)
        frame = self.snapshot()
        if frame is None:
            return None
        name = f"{prefix}_{int(time.time() * 1000)}.jpg"
        path = directory / name
        cv2.imwrite(str(path), frame)
        return path


def run_preview_loop(
    camera: CameraCapture,
    on_frame: Callable[[np.ndarray], None],
    stop_event: threading.Event,
    fps_limit: float = 30.0,
) -> None:
    interval = 1.0 / max(fps_limit, 1.0)
    while not stop_event.is_set():
        ok, frame = camera.read_frame()
        if ok and frame is not None:
            on_frame(frame)
        time.sleep(interval)
