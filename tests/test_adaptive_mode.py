"""
Tests for the adaptive content-aware paired-block selection mode.

Tests cover:
1. Deterministic ranking with same key produces identical ordering
2. Different keys produce different orderings
3. Encoder/decoder use identical candidate ordering
4. Single-frame adaptive round-trip
5. Multi-frame adaptive round-trip
6. Capacity rejection in adaptive mode
7. Fixed mode regression tests
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from modules.steganography.spatial.paired_block import (
    BLOCK_SIZE,
    GAP,
    DELTA,
    CHANNEL,
    get_block_pairs,
    compute_block_pair_complexity,
    select_eligible_pairs,
    rank_pairs_deterministic,
    derive_selection_key,
    get_adaptive_block_pairs,
    embed_payload,
    extract_payload,
)
from modules.pipeline.spatial_video_pipeline import (
    embed_spatial_video,
    extract_spatial_video,
    extract_spatial_video_legacy,
)
from config.config import EmbeddingConfig

KEY_FILE = Path("input/keys/test_aes_key.bin")

needs_key = pytest.mark.skipif(
    not KEY_FILE.exists(),
    reason="test AES key not available",
)

WIDTH, HEIGHT = 1920, 1080  # 1080p for sufficient adaptive capacity
FRAMES = 4
SECRET_SMALL = b"Hi!"  # Very small - 3 bytes
SECRET_MEDIUM = b"Hello adaptive steganography!"  # ~29 bytes


def _textured_frame(i: int):
    """Frame with texture variation for complexity scoring."""
    x = np.linspace(0, 255, WIDTH, dtype=np.float32)[None, :]
    y = np.linspace(0, 255, HEIGHT, dtype=np.float32)[:, None]
    pattern = (np.sin(x * 0.1 + i) * 50 + np.cos(y * 0.05) * 30).astype(np.float32)
    base = np.clip(x * 0.5 + y * 0.3 + pattern + i * 10, 0, 255).astype(np.uint8)
    return np.dstack([base, base, base])


def _flat_frame(i: int):
    """Mostly flat frame with minimal texture."""
    x = np.linspace(100, 120, WIDTH, dtype=np.float32)[None, :]
    y = np.linspace(100, 120, HEIGHT, dtype=np.float32)[:, None]
    base = np.clip(x + y + i, 0, 255).astype(np.uint8)
    return np.dstack([base, base, base])


def _write_video(path: Path, frames: int, frame_gen=_textured_frame):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (WIDTH, HEIGHT)
    )
    assert writer.isOpened()
    for i in range(frames):
        writer.write(frame_gen(i))
    writer.release()


class TestDeterministicRanking:
    """Tests for the core deterministic ranking functions."""

    @needs_key
    def test_same_key_produces_identical_ordering(self):
        """Same AES key must produce identical block-pair ordering."""
        frame = _textured_frame(0)
        aes_key = KEY_FILE.read_bytes()

        pairs1, _, _ = get_adaptive_block_pairs(frame, aes_key)
        pairs2, _, _ = get_adaptive_block_pairs(frame, aes_key)

        assert len(pairs1) == len(pairs2)
        for p1, p2 in zip(pairs1, pairs2):
            assert p1 == p2, "Same key must produce identical ordering"

    @needs_key
    def test_different_keys_produce_different_orderings(self):
        """Different keys should produce different orderings (with high probability)."""
        frame = _textured_frame(0)
        aes_key1 = KEY_FILE.read_bytes()
        # Create a different key by flipping one bit
        aes_key2 = bytearray(aes_key1)
        aes_key2[0] ^= 0x01
        aes_key2 = bytes(aes_key2)

        pairs1, _, _ = get_adaptive_block_pairs(frame, aes_key1)
        pairs2, _, _ = get_adaptive_block_pairs(frame, aes_key2)

        # They should differ (extremely unlikely to be identical with different seeds)
        assert pairs1 != pairs2, "Different keys should produce different orderings"

    def test_stable_sorting_with_equal_scores(self):
        """Equal complexity scores should be sorted by original index ascending."""
        # Create a frame where many blocks have similar/identical complexity
        frame = _flat_frame(0)

        all_pairs = get_block_pairs(frame.shape[0], frame.shape[1])
        scores = compute_block_pair_complexity(frame, all_pairs, method="local_variance")

        # With flat frame, many scores should be very similar
        eligible = select_eligible_pairs(all_pairs, scores, keep_fraction=0.5)

        # The eligible indices should be sorted by score desc, then by index asc
        for i in range(len(eligible) - 1):
            idx1, idx2 = eligible[i], eligible[i + 1]
            if scores[idx1] == scores[idx2]:
                assert idx1 < idx2, "Equal scores should sort by ascending index"

    def test_select_eligible_pairs_rejects_invalid_keep_fraction(self):
        """select_eligible_pairs must reject invalid keep_fraction values."""
        frame = _textured_frame(0)
        all_pairs = get_block_pairs(frame.shape[0], frame.shape[1])
        scores = compute_block_pair_complexity(frame, all_pairs)

        # Negative keep fraction
        with pytest.raises(ValueError, match="keep_fraction must be greater than 0"):
            select_eligible_pairs(all_pairs, scores, keep_fraction=-0.1)

        # Zero keep fraction
        with pytest.raises(ValueError, match="keep_fraction must be greater than 0"):
            select_eligible_pairs(all_pairs, scores, keep_fraction=0.0)

        # Keep fraction > 1
        with pytest.raises(ValueError, match="keep_fraction must be less than or equal to 1"):
            select_eligible_pairs(all_pairs, scores, keep_fraction=1.5)

        # Non-finite values
        with pytest.raises(ValueError, match="keep_fraction must be finite"):
            select_eligible_pairs(all_pairs, scores, keep_fraction=float('inf'))
        with pytest.raises(ValueError, match="keep_fraction must be finite"):
            select_eligible_pairs(all_pairs, scores, keep_fraction=float('nan'))

    def test_select_eligible_pairs_rejects_score_count_mismatch(self):
        """select_eligible_pairs must reject score count mismatch."""
        frame = _textured_frame(0)
        all_pairs = get_block_pairs(frame.shape[0], frame.shape[1])
        scores = compute_block_pair_complexity(frame, all_pairs)

        # Too many scores
        with pytest.raises(ValueError, match="must match number of block pairs"):
            select_eligible_pairs(all_pairs, np.concatenate([scores, [0.0]]), keep_fraction=0.5)

        # Too few scores
        with pytest.raises(ValueError, match="must match number of block pairs"):
            select_eligible_pairs(all_pairs, scores[:-1], keep_fraction=0.5)

    def test_select_eligible_pairs_rejects_nan_inf_scores(self):
        """select_eligible_pairs must reject NaN/Inf scores."""
        frame = _textured_frame(0)
        all_pairs = get_block_pairs(frame.shape[0], frame.shape[1])
        scores = compute_block_pair_complexity(frame, all_pairs).copy()

        # NaN score
        scores[0] = np.nan
        with pytest.raises(ValueError, match="Complexity scores contain NaN"):
            select_eligible_pairs(all_pairs, scores, keep_fraction=0.5)

        # Infinite score
        scores[0] = np.inf
        with pytest.raises(ValueError, match="Complexity scores contain infinite values"):
            select_eligible_pairs(all_pairs, scores, keep_fraction=0.5)

    def test_select_eligible_pairs_valid_range(self):
        """Valid keep_fraction values produce expected results."""
        frame = _textured_frame(0)
        all_pairs = get_block_pairs(frame.shape[0], frame.shape[1])
        scores = compute_block_pair_complexity(frame, all_pairs)

        # keep_fraction=1.0 gives all pairs
        eligible_1 = select_eligible_pairs(all_pairs, scores, keep_fraction=1.0)
        assert len(eligible_1) == len(all_pairs)

        # keep_fraction=0.5 gives half (rounded up to at least 1)
        eligible_half = select_eligible_pairs(all_pairs, scores, keep_fraction=0.5)
        expected = max(1, int(len(all_pairs) * 0.5))
        assert len(eligible_half) == expected

    def test_no_nan_or_infinite_scores(self):
        """Scores should never contain NaN or infinite values."""
        frame = _textured_frame(0)
        all_pairs = get_block_pairs(frame.shape[0], frame.shape[1])

        for method in ["gradient_variance", "local_variance"]:
            scores = compute_block_pair_complexity(frame, all_pairs, method=method)
            assert not np.any(np.isnan(scores)), f"{method}: NaN scores found"
            assert not np.any(np.isinf(scores)), f"{method}: Infinite scores found"
            assert np.all(scores >= 0), f"{method}: Negative scores found"

    def test_all_returned_indices_valid(self):
        """All returned indices must be valid block pair indices."""
        frame = _textured_frame(0)
        all_pairs = get_block_pairs(frame.shape[0], frame.shape[1])
        scores = compute_block_pair_complexity(frame, all_pairs)

        eligible = select_eligible_pairs(all_pairs, scores, keep_fraction=0.5)

        assert np.all(eligible >= 0), "Negative indices found"
        assert np.all(eligible < len(all_pairs)), "Out-of-bounds indices found"
        assert len(np.unique(eligible)) == len(eligible), "Duplicate indices found"


class TestKeyDerivation:
    """Tests for HKDF-SHA256 key derivation."""

    @needs_key
    def test_derive_selection_key_output_length(self):
        """Derived key should have specified length."""
        aes_key = KEY_FILE.read_bytes()

        key_16 = derive_selection_key(aes_key, key_length=16)
        key_32 = derive_selection_key(aes_key, key_length=32)
        key_64 = derive_selection_key(aes_key, key_length=64)

        assert len(key_16) == 16
        assert len(key_32) == 32
        assert len(key_64) == 64

    @needs_key
    def test_derive_selection_key_deterministic(self):
        """Same inputs must produce identical derived key."""
        aes_key = KEY_FILE.read_bytes()
        salt = b"test-salt"

        key1 = derive_selection_key(aes_key, salt=salt, key_length=32)
        key2 = derive_selection_key(aes_key, salt=salt, key_length=32)

        assert key1 == key2

    @needs_key
    def test_derive_selection_key_different_salt_different_output(self):
        """Different salts must produce different derived keys."""
        aes_key = KEY_FILE.read_bytes()

        key1 = derive_selection_key(aes_key, salt=b"salt1", key_length=32)
        key2 = derive_selection_key(aes_key, salt=b"salt2", key_length=32)

        assert key1 != key2

    @needs_key
    def test_derive_selection_key_rejects_invalid_aes_key(self):
        """Should reject non-32-byte AES keys."""
        with pytest.raises(ValueError, match="AES key must be 32 bytes"):
            derive_selection_key(b"short", key_length=32)

    @needs_key
    def test_derive_selection_key_rejects_invalid_key_length(self):
        """Should reject invalid key_length values."""
        aes_key = KEY_FILE.read_bytes()

        # Negative key_length
        with pytest.raises(ValueError, match="key_length must be greater than 0"):
            derive_selection_key(aes_key, key_length=-1)

        # Zero key_length
        with pytest.raises(ValueError, match="key_length must be greater than 0"):
            derive_selection_key(aes_key, key_length=0)

        # key_length exceeding HKDF-SHA256 limit (8160 bytes)
        with pytest.raises(ValueError, match="key_length must not exceed 8160 bytes"):
            derive_selection_key(aes_key, key_length=8161)

    def test_derive_selection_key_hkdf_properties(self):
        """HKDF-SHA256 implementation satisfies basic properties."""
        from modules.steganography.spatial.paired_block import derive_selection_key

        # Test with 32-byte IKM (AES key size) - determinism
        ikm = KEY_FILE.read_bytes()
        salt = bytes([0x00] * 13)

        key1 = derive_selection_key(ikm, salt=salt, key_length=32)
        key2 = derive_selection_key(ikm, salt=salt, key_length=32)
        assert key1 == key2, "HKDF must be deterministic"

        # Different salt produces different output
        key3 = derive_selection_key(ikm, salt=bytes([0x01] * 13), key_length=32)
        assert key1 != key3, "Different salt must produce different output"

        # Different IKM produces different output
        key4 = derive_selection_key(bytes([0x0c] * 32), salt=salt, key_length=32)
        assert key1 != key4, "Different IKM must produce different output"

        # Output length matches request
        for length in [16, 32, 48, 64]:
            key = derive_selection_key(ikm, salt=salt, key_length=length)
            assert len(key) == length, f"Length {length} mismatch"

    def test_derive_selection_key_hkdf_rfc5869(self):
        """HKDF-SHA256 RFC 5869 test vector (Section 3.1)."""
        from modules.steganography.spatial.paired_block import _test_hkdf_rfc5869

        assert _test_hkdf_rfc5869(), "HKDF-SHA256 does not match RFC 5869 test vector"


class TestAdaptiveSingleFrame:
    """Single-frame adaptive embedding/extraction tests."""

    @needs_key
    def test_single_frame_adaptive_round_trip(self, tmp_path):
        """Adaptive embed + extract on single frame should recover payload."""
        frame = _textured_frame(0)
        aes_key = KEY_FILE.read_bytes()

        # Get adaptive pairs first to know capacity
        ordered_pairs, _, _ = get_adaptive_block_pairs(frame, aes_key)
        capacity = len(ordered_pairs)

        # Use payload that fits in adaptive capacity
        payload = "10101011001100111100001111" * (capacity // 26)  # Fit in capacity
        payload = payload[:capacity]

        # Embed
        stego_frame, embedded = embed_payload(
            frame, payload, ordered_pairs=ordered_pairs
        )
        assert embedded == len(payload)

        # Extract
        recovered = extract_payload(
            frame, stego_frame, len(payload), ordered_pairs=ordered_pairs
        )

        assert recovered == payload

    @needs_key
    def test_adaptive_vs_fixed_produce_different_stego(self):
        """Adaptive and fixed modes should produce different stego frames."""
        frame = _textured_frame(0)
        aes_key = KEY_FILE.read_bytes()

        # Get capacities
        ordered_pairs, _, _ = get_adaptive_block_pairs(frame, aes_key)
        adaptive_capacity = len(ordered_pairs)
        fixed_pairs = get_block_pairs(frame.shape[0], frame.shape[1])
        fixed_capacity = len(fixed_pairs)

        # Use payload that fits in both
        payload = "10101011001100111100001111" * (min(adaptive_capacity, fixed_capacity) // 26)
        payload = payload[:min(adaptive_capacity, fixed_capacity)]

        stego_adaptive, _ = embed_payload(frame, payload, ordered_pairs=ordered_pairs)
        stego_fixed, _ = embed_payload(frame, payload, ordered_pairs=None)

        # They should differ because different block pairs are used
        assert not np.array_equal(stego_adaptive, stego_fixed)

    @needs_key
    def test_capacity_rejection_adaptive_mode(self):
        """Payload exceeding adaptive capacity should be rejected."""
        frame = _textured_frame(0)
        aes_key = KEY_FILE.read_bytes()

        ordered_pairs, _, _ = get_adaptive_block_pairs(frame, aes_key)
        adaptive_capacity = len(ordered_pairs)

        # Create payload larger than adaptive capacity
        large_payload = "1" * (adaptive_capacity + 1)

        with pytest.raises(ValueError, match="Payload requires.*bits"):
            embed_payload(frame, large_payload, ordered_pairs=ordered_pairs)

    @needs_key
    def test_encoder_decoder_independent_ordering(self):
        """Encoder and decoder independently generate identical ordered pairs."""
        frame = _textured_frame(0)
        aes_key = KEY_FILE.read_bytes()

        # Encoder generates ordered pairs
        encoder_pairs, _, _ = get_adaptive_block_pairs(frame, aes_key)

        # Decoder independently generates ordered pairs using same frame and key
        decoder_pairs, _, _ = get_adaptive_block_pairs(frame, aes_key)

        # They must be identical
        assert len(encoder_pairs) == len(decoder_pairs)
        for ep, dp in zip(encoder_pairs, decoder_pairs):
            assert ep == dp

        # Embed using encoder ordering, extract using decoder ordering
        payload = "10101011001100111100001111" * (len(encoder_pairs) // 26)
        payload = payload[:len(encoder_pairs)]

        stego_frame, embedded = embed_payload(frame, payload, ordered_pairs=encoder_pairs)
        assert embedded == len(payload)

        recovered = extract_payload(
            frame, stego_frame, len(payload), ordered_pairs=decoder_pairs
        )

        assert recovered == payload, "Encoder/decoder independent ordering must match"


class TestAdaptiveMultiFrame:
    """Multi-frame adaptive video embedding/extraction tests."""

    @needs_key
    def test_multi_frame_adaptive_round_trip(self, tmp_path):
        """Full adaptive video embed/extract should recover secret."""
        cover = tmp_path / "cover.mp4"
        secret = tmp_path / "secret.bin"
        stego = tmp_path / "stego.mp4"
        recovered = tmp_path / "recovered.bin"

        _write_video(cover, FRAMES)
        secret.write_bytes(SECRET_SMALL)

        # Embed with adaptive mode
        result = embed_spatial_video(cover, secret, KEY_FILE, stego, adaptive=True)
        assert result["adaptive_mode"] is True

        # Extract with adaptive mode
        result = extract_spatial_video(cover, stego, KEY_FILE, recovered, adaptive=True)

        # Verify exact recovery
        assert recovered.read_bytes() == SECRET_SMALL
        assert result.get("adaptive_mode") is True

    @needs_key
    def test_fixed_mode_still_works(self, tmp_path):
        """Fixed (baseline) mode must remain fully functional."""
        cover = tmp_path / "cover.mp4"
        secret = tmp_path / "secret.bin"
        stego = tmp_path / "stego.mp4"
        recovered = tmp_path / "recovered.bin"

        _write_video(cover, FRAMES)
        secret.write_bytes(SECRET_SMALL)

        # Embed with fixed mode
        result = embed_spatial_video(cover, secret, KEY_FILE, stego, adaptive=False)
        assert result["adaptive_mode"] is False

        # Extract with fixed mode
        result = extract_spatial_video(cover, stego, KEY_FILE, recovered, adaptive=False)

        assert recovered.read_bytes() == SECRET_SMALL
        assert result.get("adaptive_mode") is False

    @needs_key
    def test_adaptive_extract_requires_adaptive_embed(self, tmp_path):
        """Adaptive extraction on fixed-mode stego should fail or produce wrong data."""
        cover = tmp_path / "cover.mp4"
        secret = tmp_path / "secret.bin"
        stego = tmp_path / "stego.mp4"
        recovered = tmp_path / "recovered.bin"

        _write_video(cover, FRAMES)
        secret.write_bytes(SECRET_SMALL)

        # Embed with FIXED mode
        embed_spatial_video(cover, secret, KEY_FILE, stego, adaptive=False)

        # Try to extract with ADAPTIVE mode - should fail with invalid magic
        # (adaptive decoder reads from wrong locations)
        try:
            extract_spatial_video(cover, stego, KEY_FILE, recovered, adaptive=True)
            # If no exception, data should be wrong
            recovered_data = recovered.read_bytes()
            assert recovered_data != SECRET_SMALL or len(recovered_data) != len(SECRET_SMALL)
        except ValueError as e:
            # Expected: "Invalid packet magic" or similar extraction failure
            assert "magic" in str(e).lower() or "packet" in str(e).lower()

    @needs_key
    def test_streaming_extraction_regression(self, tmp_path):
        """Existing streaming extraction must still work (fixed mode)."""
        cover = tmp_path / "cover.mp4"
        secret = tmp_path / "secret.bin"
        stego = tmp_path / "stego.mp4"
        recovered = tmp_path / "recovered.bin"

        _write_video(cover, FRAMES)
        secret.write_bytes(SECRET_MEDIUM)

        embed_spatial_video(cover, secret, KEY_FILE, stego, adaptive=False)

        # Use the main extract function (streaming)
        result = extract_spatial_video(cover, stego, KEY_FILE, recovered, adaptive=False)

        assert recovered.read_bytes() == SECRET_MEDIUM
        assert "packets_extracted" in result
        assert "frames_read_for_packets" in result
        assert "frames_scanned_per_video" in result

    @needs_key
    def test_adaptive_streaming_extraction(self, tmp_path):
        """Streaming extraction should work with adaptive mode."""
        cover = tmp_path / "cover.mp4"
        secret = tmp_path / "secret.bin"
        stego = tmp_path / "stego.mp4"
        recovered = tmp_path / "recovered.bin"

        _write_video(cover, FRAMES)
        secret.write_bytes(SECRET_SMALL)

        embed_spatial_video(cover, secret, KEY_FILE, stego, adaptive=True)

        # Streaming extract with adaptive
        result = extract_spatial_video(cover, stego, KEY_FILE, recovered, adaptive=True)

        assert recovered.read_bytes() == SECRET_SMALL


class TestAdaptiveCapacity:
    """Capacity calculation tests for adaptive mode."""

    @needs_key
    def test_adaptive_capacity_less_than_fixed(self):
        """Adaptive capacity should be <= fixed capacity (due to keep_fraction)."""
        frame = _textured_frame(0)
        aes_key = KEY_FILE.read_bytes()

        fixed_pairs = get_block_pairs(frame.shape[0], frame.shape[1])
        fixed_capacity = len(fixed_pairs)

        ordered_pairs, _, _ = get_adaptive_block_pairs(frame, aes_key)
        adaptive_capacity = len(ordered_pairs)

        expected_max = max(1, int(fixed_capacity * EmbeddingConfig.COMPLEXITY_KEEP_FRACTION))
        assert adaptive_capacity == expected_max
        assert adaptive_capacity <= fixed_capacity

    @needs_key
    def test_capacity_check_in_embed_spatial_video(self, tmp_path):
        """embed_spatial_video should check adaptive capacity per frame."""
        cover = tmp_path / "cover.mp4"
        secret = tmp_path / "secret.bin"
        stego = tmp_path / "stego.mp4"

        _write_video(cover, FRAMES)
        secret.write_bytes(SECRET_SMALL)

        # Should succeed
        result = embed_spatial_video(cover, secret, KEY_FILE, stego, adaptive=True)
        assert result["adaptive_mode"] is True

    @needs_key
    def test_adaptive_rejects_oversized_payload_fixed_accepts(self, tmp_path):
        """Adaptive mode rejects payload that fixed mode would accept."""
        cover = tmp_path / "cover.mp4"
        secret = tmp_path / "secret.bin"
        stego_fixed = tmp_path / "stego_fixed.mp4"
        stego_adaptive = tmp_path / "stego_adaptive.mp4"
        recovered_fixed = tmp_path / "recovered_fixed.bin"
        recovered_adaptive = tmp_path / "recovered_adaptive.bin"

        _write_video(cover, FRAMES)

        # Create a secret that fits in fixed capacity but exceeds adaptive capacity
        # We'll determine capacities by checking fixed vs adaptive on first frame
        frame = _textured_frame(0)
        aes_key = KEY_FILE.read_bytes()

        fixed_pairs = get_block_pairs(frame.shape[0], frame.shape[1])
        fixed_capacity = len(fixed_pairs)

        adaptive_pairs, _, _ = get_adaptive_block_pairs(frame, aes_key)
        adaptive_capacity = len(adaptive_pairs)

        # Payload size between adaptive and fixed capacity
        # Each frame packet = 64-bit header + payload bits
        # We need a payload that creates packets fitting in fixed but not adaptive
        # A simple way: create a secret that results in packets > adaptive_capacity
        # but < fixed_capacity

        # The packet format: 64-bit header + chunk data
        # MAX_CHUNK_DATA_BITS = 704, so max packet = 768 bits
        # For this test, we need a secret whose encryption+packetization creates
        # packets that fit in fixed but not adaptive

        # Let's create a secret that's right at the boundary
        # We'll make it large enough to exceed adaptive per-frame capacity
        # but small enough for fixed

        # First check if there's a meaningful difference
        if adaptive_capacity >= fixed_capacity:
            pytest.skip("Adaptive capacity >= fixed capacity; test not applicable")

        # Create a payload that produces a packet exceeding adaptive capacity
        # We need to encrypt and packetize to know exact packet size
        # As a proxy, create a secret that's large enough
        secret_data = b"x" * (adaptive_capacity // 8 + 100)  # Larger than adaptive can hold per frame
        secret.write_bytes(secret_data)

        # Fixed mode should accept (if it fits in fixed capacity)
        # Adaptive mode should reject
        try:
            result_fixed = embed_spatial_video(cover, secret, KEY_FILE, stego_fixed, adaptive=False)
            # If fixed mode also rejects, skip
            if "exceeds" in str(result_fixed).lower():
                pytest.skip("Secret too large even for fixed mode")
        except ValueError:
            pytest.skip("Secret too large even for fixed mode")

        # Adaptive mode should reject
        with pytest.raises(ValueError, match="exceeds adaptive spatial capacity"):
            embed_spatial_video(cover, secret, KEY_FILE, stego_adaptive, adaptive=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])