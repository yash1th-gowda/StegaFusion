"""Lightweight frame previews and single-frame quality metrics (UI-level only).

Only single frames are ever decoded here. The production pipeline remains the
only code that processes whole videos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from modules.evaluation.metrics import calculate_mse, calculate_psnr, calculate_ssim
from modules.pipeline.spatial_video_pipeline import get_video_info

DIFF_AMPLIFICATION = 40


def read_frame(path, index: Optional[int] = None) -> np.ndarray:
    """Read one frame (BGR). index=None selects the middle frame."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {path}")
        if index is None:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            index = total // 2 if total > 0 else 0
        if index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok and index > 0:               # seek failed: fall back to the first frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Unable to read a frame from video: {path}")
        return frame
    finally:
        cap.release()


def make_thumbnail(frame: np.ndarray, max_size: Tuple[int, int]) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = min(max_size[0] / w, max_size[1] / h, 1.0)
    size = (max(int(w * scale), 1), max(int(h * scale), 1))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def video_preview(path, thumb_size: Tuple[int, int]):
    """Production video metadata plus one middle-frame thumbnail.

    Returns ((fps, width, height, frames), thumbnail_bgr).
    """
    return get_video_info(path), make_thumbnail(read_frame(path, None), thumb_size)


def bgr_to_photo(frame: np.ndarray):
    """Convert a BGR array to a Tk PhotoImage (call on the Tk main thread)."""
    from PIL import Image, ImageTk
    return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))


@dataclass
class FrameComparison:
    cover_thumb: np.ndarray
    stego_thumb: np.ndarray
    diff_thumb: np.ndarray
    mse: float
    psnr: float
    ssim: float
    frame_shape: Tuple[int, int]


def build_comparison(cover_path, stego_path, thumb_size: Tuple[int, int]) -> FrameComparison:
    """Compare frame 0 of the cover and the written stego video.

    MSE/PSNR use the BGR frames, SSIM uses grayscale, all through the existing
    production metric functions. Full-resolution frames are released on return.
    """
    cover = read_frame(cover_path, 0)
    stego = read_frame(stego_path, 0)
    if cover.shape != stego.shape:
        raise ValueError(f"Frame size mismatch: cover {cover.shape} vs stego {stego.shape}")

    mse = float(calculate_mse(cover, stego))
    psnr = float(calculate_psnr(cover, stego))
    ssim = float(calculate_ssim(cv2.cvtColor(cover, cv2.COLOR_BGR2GRAY),
                                cv2.cvtColor(stego, cv2.COLOR_BGR2GRAY)))
    diff = cv2.convertScaleAbs(cv2.absdiff(cover, stego), alpha=DIFF_AMPLIFICATION)

    return FrameComparison(
        cover_thumb=make_thumbnail(cover, thumb_size),
        stego_thumb=make_thumbnail(stego, thumb_size),
        diff_thumb=make_thumbnail(diff, thumb_size),
        mse=mse, psnr=psnr, ssim=ssim,
        frame_shape=(cover.shape[1], cover.shape[0]),
    )
