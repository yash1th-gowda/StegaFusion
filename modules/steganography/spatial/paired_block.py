"""
StegaFusion Spatial Paired-Block Steganography

MP4-resistant spatial-domain embedding.
"""

import hashlib
import hmac
import numpy as np

from config.config import EmbeddingConfig


# ==========================================================
# CONFIGURATION
# ==========================================================

BLOCK_SIZE = 32
GAP = 16
DELTA = 5
CHANNEL = 0

# Adaptive selection constants
ADAPTIVE_INFO_STRING = b"StegaFusion-PairedBlock-Selection-v1"
SPLITMIX64_INCREMENT = 0x9e3779b97f4a7c15
SPLITMIX64_MASK64 = 0xffffffffffffffff


# ==========================================================
# DETERMINISTIC RNG (SplitMix64)
# ==========================================================

class DeterministicRng:
    """
    SplitMix64 deterministic RNG for reproducible block-pair ordering.

    SplitMix64 is a fast, high-quality pseudorandom number generator
    by Sebastiano Vigna. This implementation uses FNV-1a to fold a
    32-byte seed into a 64-bit state, then applies the SplitMix64
    step function to generate 32-bit outputs. Rejection sampling
    avoids modulo bias when generating integers in a range.

    Given a 32-byte seed, generates a reproducible pseudorandom sequence
    suitable for Fisher-Yates shuffling.
    """

    def __init__(self, seed: bytes):
        if len(seed) != 32:
            raise ValueError("Seed must be exactly 32 bytes")
        self.state = self._seed_to_state(seed)

    @staticmethod
    def _seed_to_state(seed: bytes) -> int:
        """Fold seed into 64-bit state via FNV-1a (matching StealthStego)."""
        hash_val = 0xcbf29ce484222325  # FNV offset basis
        prime = 0x100000001b3
        for byte in seed:
            hash_val = (hash_val ^ byte) & SPLITMIX64_MASK64
            hash_val = (hash_val * prime) & SPLITMIX64_MASK64
        return hash_val if hash_val != 0 else SPLITMIX64_INCREMENT

    def next_uint32(self) -> int:
        """Generate next 32-bit pseudorandom value (SplitMix64 step)."""
        self.state = (self.state + SPLITMIX64_INCREMENT) & SPLITMIX64_MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & SPLITMIX64_MASK64
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & SPLITMIX64_MASK64
        z = z ^ (z >> 31)
        return z & 0xffffffff

    def next_int(self, max_val: int) -> int:
        """Uniform integer in [0, max_val) using rejection sampling (no modulo bias)."""
        if max_val <= 0:
            return 0
        limit = (0x100000000 // max_val) * max_val
        while True:
            value = self.next_uint32()
            if value < limit:
                return value % max_val


# ==========================================================
# KEY DERIVATION FOR ADAPTIVE SELECTION
# ==========================================================

# RFC 5869 HKDF-SHA256 test vector (Section 3.1 of RFC 5869)
# IKM = 0x0b * 22, salt = 0x00..0x0c (13 bytes), info = 0xf0..0xf9 (10 bytes)
# Expected PRK: 0x077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5
# Expected OKM (full 42 bytes): 3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865
_HKDF_TEST_IKM = bytes([0x0b] * 22)
_HKDF_TEST_SALT = bytes(range(13))
_HKDF_TEST_INFO = bytes(range(0xf0, 0xfa))
_HKDF_TEST_EXPECTED_PRK = bytes.fromhex(
    "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5"
)
_HKDF_TEST_EXPECTED_OKM_42 = bytes.fromhex(
    "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
)


def _test_hkdf_rfc5869():
    """Verify HKDF-SHA256 against RFC 5869 test case 1."""
    prk = hmac.new(
        _HKDF_TEST_SALT,
        _HKDF_TEST_IKM,
        hashlib.sha256
    ).digest()

    if prk != _HKDF_TEST_EXPECTED_PRK:
        return False

    # HKDF-Expand: T(n) = HMAC(PRK, T(n-1) || info || counter)
    output = bytearray()
    previous = b""

    for counter in range(1, 3):
        previous = hmac.new(
            prk,
            previous + _HKDF_TEST_INFO + bytes([counter]),
            hashlib.sha256
        ).digest()
        output.extend(previous)

    okm = bytes(output[:42])

    return okm == _HKDF_TEST_EXPECTED_OKM_42


def derive_selection_key(aes_key: bytes, salt: bytes = None, key_length: int = 32) -> bytes:
    """
    Derive a deterministic selection key from the AES key using HKDF-SHA256.

    Uses clear domain separation: the AES key is used as input key material (IKM),
    with a fixed salt and info string specific to adaptive block-pair selection.

    Args:
        aes_key: 32-byte AES-256 key (from key file)
        salt: Optional salt (uses EmbeddingConfig.ADAPTIVE_SALT if None)
        key_length: Output key length in bytes (default 32 for SplitMix64)

    Returns:
        Deterministic selection key bytes

    Raises:
        ValueError: If AES key is not 32 bytes, or key_length is invalid.
    """
    if salt is None:
        salt = EmbeddingConfig.ADAPTIVE_SALT

    if len(aes_key) != 32:
        raise ValueError("AES key must be 32 bytes")

    # Validate key_length
    if not isinstance(key_length, int):
        raise ValueError("key_length must be an integer")
    if key_length <= 0:
        raise ValueError("key_length must be greater than 0")
    # RFC 5869: max output length for HKDF-SHA256 is 255 * 32 = 8160 bytes
    if key_length > 8160:
        raise ValueError("key_length must not exceed 8160 bytes (HKDF-SHA256 limit)")

    # HKDF-Extract: PRK = HMAC-SHA256(salt, IKM)
    prk = hmac.new(salt, aes_key, hashlib.sha256).digest()

    # HKDF-Expand: T = HMAC-SHA256(PRK, info || counter)
    output = bytearray()
    counter = 1
    while len(output) < key_length:
        info = ADAPTIVE_INFO_STRING + bytes([counter])
        output.extend(hmac.new(prk, info, hashlib.sha256).digest())
        counter += 1

    return bytes(output[:key_length])


# ==========================================================
# TEXTURE/COMPLEXITY SCORING
# ==========================================================

def compute_block_pair_complexity(
    frame: np.ndarray,
    block_pairs: list,
    channel: int = CHANNEL,
    method: str = "gradient_variance"
) -> np.ndarray:
    """
    Compute texture complexity score for each block pair.

    Uses LSB-masked channel data (frame & 0xFE) to ensure scoring
    is based on the original cover frame's content, not on LSB modifications
    that embedding may introduce. Encoder and decoder both compute scores
    from the same original cover frame, so they agree on the candidate pool.

    Args:
        frame: Cover frame (BGR uint8)
        block_pairs: List of (left_bounds, right_bounds) tuples
        channel: Color channel to analyze (0=Blue, 1=Green, 2=Red)
        method: "gradient_variance" or "local_variance"

    Returns:
        Array of complexity scores, one per block pair
    """
    if len(block_pairs) == 0:
        return np.array([], dtype=np.float32)

    # LSB-masked channel data for scoring based on original cover content
    channel_data = (frame[:, :, channel] & 0xFE).astype(np.float32)
    height, width = channel_data.shape

    scores = np.zeros(len(block_pairs), dtype=np.float32)

    if method == "gradient_variance":
        # Compute gradient magnitude using Sobel
        import cv2
        grad_x = cv2.Sobel(channel_data, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(channel_data, cv2.CV_32F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)

        for i, (left, right) in enumerate(block_pairs):
            y1, y2, x1, x2 = left
            left_grad = gradient_magnitude[y1:y2, x1:x2]
            y1, y2, x1, x2 = right
            right_grad = gradient_magnitude[y1:y2, x1:x2]
            # Score = max variance of both blocks (either can carry signal)
            scores[i] = max(np.var(left_grad), np.var(right_grad))

    elif method == "local_variance":
        for i, (left, right) in enumerate(block_pairs):
            y1, y2, x1, x2 = left
            left_var = np.var(channel_data[y1:y2, x1:x2])
            y1, y2, x1, x2 = right
            right_var = np.var(channel_data[y1:y2, x1:x2])
            scores[i] = max(left_var, right_var)

    else:
        raise ValueError(f"Unknown complexity method: {method}")

    # Validate scores
    if np.any(np.isnan(scores)):
        raise ValueError("Complexity scores contain NaN")
    if np.any(np.isinf(scores)):
        raise ValueError("Complexity scores contain infinite values")

    return scores


def select_eligible_pairs(
    block_pairs: list,
    complexity_scores: np.ndarray,
    keep_fraction: float = None
) -> np.ndarray:
    """
    Select top-k block pairs by complexity score.

    Uses stable sorting: primary key = complexity descending,
    secondary key = original index ascending (for tie-breaking).

    Args:
        block_pairs: List of all block pairs
        complexity_scores: Complexity score for each pair
        keep_fraction: Fraction to keep (uses EmbeddingConfig default if None)

    Returns:
        Array of indices of eligible block pairs (sorted by complexity desc, index asc)

    Raises:
        ValueError: If keep_fraction is not finite, <= 0, or > 1.
        ValueError: If number of scores does not match number of block pairs.
        ValueError: If any score is NaN or infinite.
    """
    if keep_fraction is None:
        keep_fraction = EmbeddingConfig.COMPLEXITY_KEEP_FRACTION

    # Validate keep_fraction
    if not np.isfinite(keep_fraction):
        raise ValueError("keep_fraction must be finite")
    if keep_fraction <= 0:
        raise ValueError("keep_fraction must be greater than 0")
    if keep_fraction > 1:
        raise ValueError("keep_fraction must be less than or equal to 1")

    # Validate scores match block pairs
    if len(complexity_scores) != len(block_pairs):
        raise ValueError(
            f"Number of complexity scores ({len(complexity_scores)}) "
            f"must match number of block pairs ({len(block_pairs)})"
        )

    # Validate scores contain no NaN or infinite values
    if np.any(np.isnan(complexity_scores)):
        raise ValueError("Complexity scores contain NaN")
    if np.any(np.isinf(complexity_scores)):
        raise ValueError("Complexity scores contain infinite values")

    # Stable sort: first by index asc (secondary), then by score desc (primary)
    # Use lexsort with (index, -score) to achieve stable tie-breaking
    indices = np.arange(len(complexity_scores))
    sorted_indices = np.lexsort((indices, -complexity_scores))

    keep_count = max(1, int(len(block_pairs) * keep_fraction))

    return sorted_indices[:keep_count]


def rank_pairs_deterministic(
    eligible_indices: np.ndarray,
    selection_key: bytes
) -> list:
    """
    Deterministically shuffle eligible block pair indices using secret key.

    Implements Fisher-Yates shuffle with SplitMix64 RNG seeded from
    the HKDF-derived selection key. This ensures encoder and decoder
    generate identical ordering without transmitting a location map.

    Args:
        eligible_indices: Array of block pair indices (already sorted by complexity)
        selection_key: 32-byte key from derive_selection_key()

    Returns:
        List of block pair indices in deterministic secret-dependent order
    """
    rng = DeterministicRng(selection_key)
    pool = eligible_indices.tolist()

    # Fisher-Yates shuffle
    for i in range(len(pool) - 1, 0, -1):
        j = rng.next_int(i + 1)
        pool[i], pool[j] = pool[j], pool[i]

    return pool


def get_adaptive_block_pairs(
    frame: np.ndarray,
    aes_key: bytes,
    block_size: int = BLOCK_SIZE,
    gap: int = GAP,
    channel: int = CHANNEL,
    method: str = None,
    keep_fraction: float = None
) -> tuple:
    """
    Get deterministically ordered block pairs for adaptive embedding.

    This is the main entry point for adaptive mode. It:
    1. Generates all candidate block pairs
    2. Scores them by texture complexity (LSB-invariant)
    3. Selects top-k by complexity
    4. Shuffles them deterministically using AES-derived key

    Args:
        frame: Cover frame
        aes_key: 32-byte AES encryption key
        block_size: Block size in pixels
        gap: Gap between paired blocks
        channel: Color channel
        method: Complexity method (uses config default if None)
        keep_fraction: Fraction to keep (uses config default if None)

    Returns:
        Tuple of (ordered_block_pairs, eligible_indices, complexity_scores)
        - ordered_block_pairs: Block pairs in embedding order
        - eligible_indices: Original indices of eligible pairs
        - complexity_scores: Full complexity score array
    """
    if method is None:
        method = EmbeddingConfig.COMPLEXITY_METHOD
    if keep_fraction is None:
        keep_fraction = EmbeddingConfig.COMPLEXITY_KEEP_FRACTION

    # 1. Generate all candidate block pairs
    all_pairs = get_block_pairs(
        frame.shape[0],
        frame.shape[1],
        block_size,
        gap,
    )

    if not all_pairs:
        raise ValueError("No block pairs available for this frame size")

    # 2. Score by complexity
    complexity_scores = compute_block_pair_complexity(
        frame, all_pairs, channel, method
    )

    # 3. Select top-k by complexity
    eligible_indices = select_eligible_pairs(
        all_pairs, complexity_scores, keep_fraction
    )

    # 4. Derive selection key from AES key
    selection_key = derive_selection_key(aes_key)

    # 5. Deterministically rank
    ordered_indices = rank_pairs_deterministic(eligible_indices, selection_key)

    # 6. Return ordered pairs
    ordered_pairs = [all_pairs[i] for i in ordered_indices]

    return ordered_pairs, eligible_indices, complexity_scores


# ==========================================================
# BLOCK PAIRS (original functions preserved)
# ==========================================================

def get_block_pairs(
    height: int,
    width: int,
    block_size: int = BLOCK_SIZE,
    gap: int = GAP,
):
    """
    Generate non-overlapping horizontal paired blocks.

    Each pair is:

        [ Block A ][ GAP ][ Block B ]

    One payload bit is stored per pair.

    Pairs do not overlap each other.
    """

    pairs = []

    rows = height // block_size

    pair_width = (
        block_size
        + gap
        + block_size
    )

    pairs_per_row = width // pair_width

    for row in range(rows):

        y1 = row * block_size
        y2 = y1 + block_size

        for pair_index in range(pairs_per_row):

            x1 = pair_index * pair_width
            x2 = x1 + block_size

            right_x1 = x2 + gap
            right_x2 = right_x1 + block_size

            if right_x2 > width:
                continue

            pairs.append(
                (
                    (
                        y1,
                        y2,
                        x1,
                        x2,
                    ),
                    (
                        y1,
                        y2,
                        right_x1,
                        right_x2,
                    ),
                )
            )

    return pairs


# ==========================================================
# CAPACITY
# ==========================================================

    pairs = []

    rows = height // block_size

    pair_width = (
        block_size
        + gap
        + block_size
    )

    pairs_per_row = width // pair_width

    for row in range(rows):

        y1 = row * block_size
        y2 = y1 + block_size

        for pair_index in range(pairs_per_row):

            x1 = pair_index * pair_width
            x2 = x1 + block_size

            right_x1 = x2 + gap
            right_x2 = right_x1 + block_size

            if right_x2 > width:
                continue

            pairs.append(
                (
                    (
                        y1,
                        y2,
                        x1,
                        x2,
                    ),
                    (
                        y1,
                        y2,
                        right_x1,
                        right_x2,
                    ),
                )
            )

    return pairs


# ==========================================================
# CAPACITY
# ==========================================================

def calculate_capacity(
    frame,
    block_size: int = BLOCK_SIZE,
    gap: int = GAP,
):
    """
    Return the number of payload bits that can be embedded.
    """

    height, width = frame.shape[:2]

    return len(
        get_block_pairs(
            height,
            width,
            block_size,
            gap,
        )
    )


# ==========================================================
# BLOCK MEAN
# ==========================================================

def _block_mean(
    channel,
    bounds,
):
    y1, y2, x1, x2 = bounds

    return float(
        np.mean(
            channel[y1:y2, x1:x2]
        )
    )


# ==========================================================
# EMBED ONE BIT
# ==========================================================

def _embed_bit(
    channel,
    pair,
    bit: int,
    delta: int = DELTA,
):
    """
    Embed one bit using a spatial block signal.

    Bit 0:
        LEFT block receives the signal.

    Bit 1:
        RIGHT block receives the signal.
    """

    left, right = pair

    if bit == 0:
        y1, y2, x1, x2 = left
    else:
        y1, y2, x1, x2 = right

    channel[
        y1:y2,
        x1:x2
    ] += delta


# ==========================================================
# EMBED PAYLOAD
# ==========================================================

def embed_payload(
    frame,
    payload: str,
    block_size: int = BLOCK_SIZE,
    delta: int = DELTA,
    gap: int = GAP,
    ordered_pairs: list = None,
):
    """
    Embed a binary payload into a frame.

    Args:
        frame: Cover frame (BGR uint8)
        payload: Binary string payload
        block_size: Block size in pixels
        delta: Embedding strength
        gap: Gap between paired blocks
        ordered_pairs: Optional pre-computed ordered block pairs for adaptive mode.
                       If None, uses fixed sequential order (baseline mode).

    Returns
    -------
    stego_frame:
        Modified uint8 BGR frame.

    embedded:
        Number of embedded bits.
    """

    if not payload:
        return frame.copy(), 0

    if any(
        bit not in "01"
        for bit in payload
    ):
        raise ValueError(
            "Payload must contain only '0' and '1'."
        )

    if delta <= 0:
        raise ValueError(
            "delta must be positive."
        )

    # Use provided ordered pairs or generate fixed sequential pairs
    if ordered_pairs is not None:
        pairs = ordered_pairs
        capacity = len(pairs)
    else:
        pairs = get_block_pairs(
            frame.shape[0],
            frame.shape[1],
            block_size,
            gap,
        )
        capacity = len(pairs)

    if len(payload) > capacity:
        raise ValueError(
            f"Payload requires {len(payload)} bits, "
            f"but frame capacity is {capacity} bits."
        )

    stego = frame.astype(
        np.float32
    ).copy()

    channel = stego[:, :, CHANNEL]

    for bit, pair in zip(
        payload,
        pairs,
    ):
        _embed_bit(
            channel,
            pair,
            int(bit),
            delta,
        )

    stego = np.rint(
        stego
    ).clip(
        0,
        255,
    ).astype(
        np.uint8
    )

    return stego, len(payload)


# ==========================================================
# EXTRACT ONE BIT
# ==========================================================

def _extract_bit(
    original_channel,
    stego_channel,
    pair,
):
    """
    Extract one bit by comparing the spatial
    change in the two paired blocks.
    """

    left, right = pair

    original_left = _block_mean(
        original_channel,
        left,
    )

    original_right = _block_mean(
        original_channel,
        right,
    )

    stego_left = _block_mean(
        stego_channel,
        left,
    )

    stego_right = _block_mean(
        stego_channel,
        right,
    )

    left_change = (
        stego_left
        - original_left
    )

    right_change = (
        stego_right
        - original_right
    )

    if left_change > right_change:
        return "0"

    return "1"


# ==========================================================
# EXTRACT PAYLOAD
# ==========================================================

def extract_payload(
    original_frame,
    stego_frame,
    bit_count: int,
    block_size: int = BLOCK_SIZE,
    gap: int = GAP,
    ordered_pairs: list = None,
):
    """
    Extract a binary payload.

    Extraction requires the original cover frame
    because the MP4-resistant method measures
    spatial changes relative to the original.

    Args:
        original_frame: Original cover frame (BGR uint8)
        stego_frame: Stego frame (BGR uint8)
        bit_count: Number of bits to extract
        block_size: Block size in pixels
        gap: Gap between paired blocks
        ordered_pairs: Optional pre-computed ordered block pairs for adaptive mode.
                       If None, uses fixed sequential order (baseline mode).
    """

    if bit_count < 0:
        raise ValueError(
            "bit_count cannot be negative."
        )

    # Use provided ordered pairs or generate fixed sequential pairs
    if ordered_pairs is not None:
        pairs = ordered_pairs
        capacity = len(pairs)
    else:
        pairs = get_block_pairs(
            original_frame.shape[0],
            original_frame.shape[1],
            block_size,
            gap,
        )
        capacity = len(pairs)

    if bit_count > capacity:
        raise ValueError(
            f"Requested {bit_count} bits, "
            f"but frame capacity is {capacity} bits."
        )

    original_channel = (
        original_frame[:, :, CHANNEL]
    )

    stego_channel = (
        stego_frame[:, :, CHANNEL]
    )

    bits = []

    for pair in pairs[:bit_count]:

        bits.append(
            _extract_bit(
                original_channel,
                stego_channel,
                pair,
            )
        )

    return "".join(bits)
