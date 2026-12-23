"""
Experimental comparison between baseline (fixed) and adaptive modes.

Measures:
- PSNR, SSIM, MSE
- Embedding time
- Extraction time
- Memory usage
- Exact recovery verification
"""

import sys
sys.path.insert(0, '.')

from pathlib import Path
import time
import numpy as np
import cv2

from modules.evaluation.metrics import calculate_psnr, calculate_ssim, calculate_mse
from modules.pipeline.spatial_video_pipeline import (
    embed_spatial_video,
    extract_spatial_video,
)
from modules.integrity.integrity import verify_files

KEY_FILE = Path("input/keys/test_aes_key.bin")

WIDTH, HEIGHT = 1920, 1080
FRAMES = 4
SECRET = b"Hi!"  # 3 bytes - small enough for adaptive capacity


def _textured_frame(i: int):
    x = np.linspace(0, 255, WIDTH, dtype=np.float32)[None, :]
    y = np.linspace(0, 255, HEIGHT, dtype=np.float32)[:, None]
    pattern = (np.sin(x * 0.1 + i) * 50 + np.cos(y * 0.05) * 30).astype(np.float32)
    base = np.clip(x * 0.5 + y * 0.3 + pattern + i * 10, 0, 255).astype(np.uint8)
    return np.dstack([base, base, base])


def _write_video(path: Path, frames: int):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (WIDTH, HEIGHT)
    )
    for i in range(frames):
        writer.write(_textured_frame(i))
    writer.release()


def measure_memory_mb():
    """Approximate current process memory in MB."""
    try:
        import psutil
        import os
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    except ImportError:
        return 0.0  # psutil not available


def run_comparison():
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        cover = tmpdir / "cover.mp4"
        secret = tmpdir / "secret.bin"
        stego_fixed = tmpdir / "stego_fixed.mp4"
        stego_adaptive = tmpdir / "stego_adaptive.mp4"
        recovered_fixed = tmpdir / "recovered_fixed.bin"
        recovered_adaptive = tmpdir / "recovered_adaptive.bin"

        _write_video(cover, FRAMES)
        secret.write_bytes(SECRET)

        print(f"Cover: {WIDTH}x{HEIGHT}, {FRAMES} frames")
        print(f"Secret: {len(SECRET)} bytes")
        print(f"{'='*60}")

        results = {}

        for mode_name, adaptive_flag, stego_path, recovered_path in [
            ("FIXED (baseline)", False, stego_fixed, recovered_fixed),
            ("ADAPTIVE", True, stego_adaptive, recovered_adaptive),
        ]:
            print(f"\n--- {mode_name} ---")

            # Embedding
            mem_before = measure_memory_mb()
            t0 = time.perf_counter()
            embed_result = embed_spatial_video(cover, secret, KEY_FILE, stego_path, adaptive=adaptive_flag)
            t1 = time.perf_counter()
            mem_after = measure_memory_mb()

            embed_time = t1 - t0
            mem_peak = mem_after - mem_before

            print(f"Embed time: {embed_time:.3f}s")
            print(f"Memory delta: {mem_peak:.1f} MB")
            print(f"Adaptive mode: {embed_result.get('adaptive_mode')}")
            print(f"Packets: {embed_result['packet_count']}")
            print(f"Frames used: {embed_result['embedded_frames']}")
            print(f"Payload bits: {embed_result['payload_bits']}")

            # Quality metrics on frame 0
            cap_cover = cv2.VideoCapture(str(cover))
            cap_stego = cv2.VideoCapture(str(stego_path))
            _, cover_frame = cap_cover.read()
            _, stego_frame = cap_stego.read()
            cap_cover.release()
            cap_stego.release()

            psnr = calculate_psnr(cover_frame, stego_frame)
            ssim = calculate_ssim(cover_frame, stego_frame)
            mse = calculate_mse(cover_frame, stego_frame)

            print(f"PSNR: {psnr:.2f} dB")
            print(f"SSIM: {ssim:.4f}")
            print(f"MSE: {mse:.4f}")

            # Extraction
            t0 = time.perf_counter()
            extract_result = extract_spatial_video(cover, stego_path, KEY_FILE, recovered_path, adaptive=adaptive_flag)
            t1 = time.perf_counter()

            extract_time = t1 - t0
            print(f"Extract time: {extract_time:.3f}s")

            # Verification
            verification = verify_files(secret, recovered_path)
            print(f"Byte match: {verification.byte_match}")
            print(f"SHA-256 match: {verification.sha256_match}")
            print(f"Original size: {verification.original_size}")
            print(f"Recovered size: {verification.recovered_size}")

            results[mode_name] = {
                "embed_time": embed_time,
                "extract_time": extract_time,
                "mem_delta": mem_peak,
                "psnr": psnr,
                "ssim": ssim,
                "mse": mse,
                "byte_match": verification.byte_match,
                "sha256_match": verification.sha256_match,
                "packets": embed_result['packet_count'],
                "frames_used": embed_result['embedded_frames'],
            }

        # Summary comparison
        print(f"\n{'='*60}")
        print("COMPARISON SUMMARY")
        print(f"{'='*60}")
        print(f"{'Metric':<25} {'FIXED':>12} {'ADAPTIVE':>12} {'Delta':>12}")
        print("-" * 60)

        for metric in ["embed_time", "extract_time", "mem_delta", "psnr", "ssim", "mse"]:
            fixed_val = results["FIXED (baseline)"][metric]
            adaptive_val = results["ADAPTIVE"][metric]
            delta = adaptive_val - fixed_val
            unit = "s" if "time" in metric else ("MB" if metric == "mem_delta" else ("dB" if metric == "psnr" else ""))
            print(f"{metric:<25} {fixed_val:>12.3f} {adaptive_val:>12.3f} {delta:>+12.3f} {unit}")

        print(f"\nExact recovery: FIXED={results['FIXED (baseline)']['byte_match']}, ADAPTIVE={results['ADAPTIVE']['byte_match']}")
        print(f"SHA-256 match:  FIXED={results['FIXED (baseline)']['sha256_match']}, ADAPTIVE={results['ADAPTIVE']['sha256_match']}")


if __name__ == "__main__":
    run_comparison()