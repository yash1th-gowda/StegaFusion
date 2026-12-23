"""
Tests for the streaming extract_spatial_video().

The streaming implementation must recover exactly what the original
all-frames-in-memory implementation (extract_spatial_video_legacy)
recovers, raise the same errors, read only the frames that carry
packets, and always release both video captures.

Synthetic 1080p videos are used so the tests do not depend on the
large demo cover videos. Tests that need the project's test AES key
are skipped when input/keys/test_aes_key.bin is absent.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

import modules.pipeline.spatial_video_pipeline as pipeline
from modules.pipeline.spatial_video_pipeline import (
    embed_spatial_video,
    extract_spatial_video,
    extract_spatial_video_legacy,
)

KEY_FILE = Path("input/keys/test_aes_key.bin")

needs_key = pytest.mark.skipif(
    not KEY_FILE.exists(),
    reason="test AES key not available",
)

WIDTH, HEIGHT = 1920, 1080
FRAMES = 8
SECRET = bytes(range(100))  # 100 bytes -> 2 frame packets


def _frame(i: int):
    """Smooth gradient frame; compresses well and is stable under MP4V."""
    x = np.linspace(40, 200, WIDTH, dtype=np.float32)[None, :]
    y = np.linspace(0, 30, HEIGHT, dtype=np.float32)[:, None]
    base = np.clip(x + y + i, 0, 255).astype(np.uint8)
    return np.dstack([base, base, base])


def _write_video(path: Path, frames: int):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (WIDTH, HEIGHT)
    )
    assert writer.isOpened()
    for i in range(frames):
        writer.write(_frame(i))
    writer.release()


@pytest.fixture(scope="module")
def stego_set(tmp_path_factory):
    if not KEY_FILE.exists():
        pytest.skip("test AES key not available")
    d = tmp_path_factory.mktemp("streaming")
    cover = d / "cover.mp4"
    secret = d / "secret.bin"
    stego = d / "stego.mp4"
    _write_video(cover, FRAMES)
    secret.write_bytes(SECRET)
    info = embed_spatial_video(cover, secret, KEY_FILE, stego)
    return dict(dir=d, cover=cover, stego=stego, secret=secret, info=info)


class _CountingCapture:
    """Proxy around cv2.VideoCapture that counts read/grab/release calls."""

    instances = []

    def __init__(self, *args, **kwargs):
        self._cap = _REAL_VIDEO_CAPTURE(*args, **kwargs)
        self.reads = 0
        self.grabs = 0
        self.releases = 0
        _CountingCapture.instances.append(self)

    def read(self):
        self.reads += 1
        return self._cap.read()

    def grab(self):
        self.grabs += 1
        return self._cap.grab()

    def release(self):
        self.releases += 1
        return self._cap.release()

    def __getattr__(self, name):
        return getattr(self._cap, name)


_REAL_VIDEO_CAPTURE = cv2.VideoCapture


@pytest.fixture
def counting_capture(monkeypatch):
    _CountingCapture.instances = []
    monkeypatch.setattr(cv2, "VideoCapture", _CountingCapture)
    return _CountingCapture


# ----------------------------------------------------------------------
# Equivalence with the original implementation
# ----------------------------------------------------------------------

@needs_key
def test_streaming_recovers_exactly_and_matches_legacy(stego_set, tmp_path):
    out_new = tmp_path / "new.bin"
    out_old = tmp_path / "old.bin"

    new = extract_spatial_video(
        stego_set["cover"], stego_set["stego"], KEY_FILE, out_new
    )
    old = extract_spatial_video_legacy(
        stego_set["cover"], stego_set["stego"], KEY_FILE, out_old
    )

    assert out_new.read_bytes() == SECRET
    assert out_old.read_bytes() == SECRET
    assert out_new.read_bytes() == out_old.read_bytes()

    # Original result keys keep their values.
    assert new["recovered_bytes"] == old["recovered_bytes"] == len(SECRET)
    assert new["payload_bits"] == old["payload_bits"]
    assert Path(new["output_file"]) == out_new


@needs_key
def test_streaming_reports_packet_and_frame_statistics(stego_set, tmp_path):
    res = extract_spatial_video(
        stego_set["cover"], stego_set["stego"], KEY_FILE, tmp_path / "o.bin"
    )
    packets = stego_set["info"]["packet_count"]
    assert res["packets_extracted"] == packets
    assert res["frames_read_for_packets"] == packets
    assert res["frames_scanned_per_video"] == FRAMES


# ----------------------------------------------------------------------
# Memory behaviour: only packet frames are retrieved, captures released
# ----------------------------------------------------------------------

@needs_key
def test_streaming_reads_only_packet_frames(stego_set, tmp_path, counting_capture):
    extract_spatial_video(
        stego_set["cover"], stego_set["stego"], KEY_FILE, tmp_path / "o.bin"
    )
    packets = stego_set["info"]["packet_count"]
    assert len(counting_capture.instances) == 2
    for cap in counting_capture.instances:
        assert cap.reads == packets          # frames retrieved
        # remaining frames are only counted; +1 is the final grab() that returns False at end of stream
        assert cap.grabs == FRAMES - packets + 1
        assert cap.releases == 1


@needs_key
def test_captures_released_when_extraction_fails(stego_set, tmp_path, counting_capture, monkeypatch):
    def boom(*args, **kwargs):
        raise ValueError("forced extraction failure")

    monkeypatch.setattr(pipeline, "extract_frame_packet", boom)
    with pytest.raises(ValueError, match="forced extraction failure"):
        extract_spatial_video(
            stego_set["cover"], stego_set["stego"], KEY_FILE, tmp_path / "o.bin"
        )
    assert len(counting_capture.instances) == 2
    assert all(c.releases == 1 for c in counting_capture.instances)
    assert not (tmp_path / "o.bin").exists()


def test_first_capture_released_when_second_cannot_be_opened(tmp_path, counting_capture):
    cover = tmp_path / "cover.mp4"
    _write_video(cover, 2)
    with pytest.raises(RuntimeError, match="Unable to open video"):
        pipeline.recover_secret_file_streaming(
            cover, tmp_path / "missing.mp4", KEY_FILE, tmp_path / "o.bin"
        )
    assert all(c.releases >= 1 for c in counting_capture.instances)


# ----------------------------------------------------------------------
# Error behaviour identical to the original implementation
# ----------------------------------------------------------------------

def _error_of(fn, *args):
    try:
        fn(*args)
    except Exception as exc:  # noqa: BLE001
        return type(exc), str(exc)
    return None, ""


@needs_key
def test_missing_inputs_raise_same_errors(stego_set, tmp_path):
    cases = [
        (tmp_path / "nope.mp4", stego_set["stego"], KEY_FILE),
        (stego_set["cover"], tmp_path / "nope.mp4", KEY_FILE),
        (stego_set["cover"], stego_set["stego"], tmp_path / "nope.bin"),
    ]
    for cover, stego, key in cases:
        new = _error_of(extract_spatial_video, cover, stego, key, tmp_path / "o.bin")
        old = _error_of(extract_spatial_video_legacy, cover, stego, key, tmp_path / "o.bin")
        assert new[0] is FileNotFoundError
        assert new == old


@needs_key
def test_unmodified_cover_raises_same_invalid_magic_error(stego_set, tmp_path):
    new = _error_of(
        extract_spatial_video, stego_set["cover"], stego_set["cover"], KEY_FILE, tmp_path / "n.bin"
    )
    old = _error_of(
        extract_spatial_video_legacy, stego_set["cover"], stego_set["cover"], KEY_FILE, tmp_path / "o.bin"
    )
    assert new[0] is ValueError
    assert "Invalid packet magic" in new[1]
    assert new == old
    assert not (tmp_path / "n.bin").exists()


@needs_key
def test_frame_count_mismatch_raises_same_error(stego_set, tmp_path):
    longer = tmp_path / "longer_cover.mp4"
    _write_video(longer, FRAMES + 3)   # same first frames, three extra frames
    new = _error_of(extract_spatial_video, longer, stego_set["stego"], KEY_FILE, tmp_path / "n.bin")
    old = _error_of(extract_spatial_video_legacy, longer, stego_set["stego"], KEY_FILE, tmp_path / "o.bin")
    assert new[0] is ValueError
    assert "different frame counts" in new[1]
    assert new == old
    assert not (tmp_path / "n.bin").exists()


@needs_key
def test_too_few_frames_raises_same_error(stego_set, tmp_path):
    packets = stego_set["info"]["packet_count"]
    assert packets >= 2  # truncate the real stego video so it ends before the last packet frame
    cap = cv2.VideoCapture(str(stego_set["stego"]))
    cut = tmp_path / "cut_stego.mp4"
    writer = cv2.VideoWriter(str(cut), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (WIDTH, HEIGHT))
    for _ in range(packets - 1):
        ok, frame = cap.read()
        assert ok
        writer.write(frame)
    cap.release()
    writer.release()
    cover_cut = tmp_path / "cover_cut.mp4"
    _write_video(cover_cut, packets - 1)
    new = _error_of(extract_spatial_video, cover_cut, cut, KEY_FILE, tmp_path / "n.bin")
    old = _error_of(extract_spatial_video_legacy, cover_cut, cut, KEY_FILE, tmp_path / "o.bin")
    assert new[0] is ValueError
    assert "enough frames" in new[1]
    assert new == old
