"""
StegaFusion Spatial Multi-Frame MP4 Video Pipeline

End-to-end spatial-domain steganography pipeline.

Workflow
--------

Embedding:

    Secret File
        ↓
    AES-256 Encryption
        ↓
    Payload Packet
        ↓
    Multi-Frame Payload Chunking
        ↓
    Frame Packet Creation
        ↓
    Spatial Paired-Block Embedding
        ↓
    MP4V Video

Extraction:

    Original Cover Video + Stego MP4
        ↓
    Spatial Paired-Block Extraction
        ↓
    Frame Packet Parsing
        ↓
    Chunk Reassembly
        ↓
    Payload Packet Parsing
        ↓
    AES-256 Decryption
        ↓
    Recovered Secret File

Important
---------
The current spatial extraction algorithm requires the original
cover video as a reference.

This pipeline therefore does NOT claim true cover-independent
blind extraction.

Validated spatial configuration:

    Block Size : 32
    Gap        : 16
    Delta      : 4
    Channel    : Blue
    Codec      : MP4V

Multi-frame configuration:

    Maximum Frame Packet : 768 bits
    Header               : 64 bits
    Maximum Chunk Data   : 704 bits
"""

from pathlib import Path

import cv2

from config.config import EmbeddingConfig

from modules.crypto.aes_decrypt import decrypt_file
from modules.crypto.aes_encrypt import encrypt_file
from modules.crypto.key_manager import load_key

from modules.steganography.payload import (
    binary_to_bytes,
    bytes_to_binary,
    create_payload_packet,
    parse_payload_packet,
    write_file,
)

from modules.steganography.spatial.paired_block import (
    BLOCK_SIZE,
    DELTA,
    GAP,
    calculate_capacity,
    embed_payload,
    extract_payload,
    get_adaptive_block_pairs,
)

from modules.steganography.multiframe_payload import (
    split_payload,
    combine_chunks,
)

from modules.steganography.multiframe_packet import (
    MAX_FRAME_BITS,
    MAX_CHUNK_DATA_BITS,
    create_packet,
    parse_packet,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

FPS_DEFAULT = 24.0


# ==========================================================
# PAYLOAD PREPARATION
# ==========================================================

def prepare_spatial_payload(
    secret_file: Path,
    key_file: Path,
) -> str:
    """
    Encrypt the secret file and create the normal
    StegaFusion payload packet.

    Returns
    -------
    str
        Complete binary payload packet.
    """

    secret_file = Path(secret_file)
    key_file = Path(key_file)

    encrypted_data = encrypt_file(
        secret_file,
        key_file,
    )

    return create_payload_packet(
        encrypted_data
    )


# ==========================================================
# VIDEO INFORMATION
# ==========================================================

def get_video_info(
    video_path: Path,
):
    """
    Read basic video information.

    Returns
    -------
    tuple
        (fps, width, height, frame_count)
    """

    video_path = Path(video_path)

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():
        raise FileNotFoundError(
            f"Unable to open video: {video_path}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    frame_count = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    cap.release()

    if fps <= 0:
        fps = FPS_DEFAULT

    return (
        fps,
        width,
        height,
        frame_count,
    )


# ==========================================================
# FRAME CAPACITY
# ==========================================================

def get_spatial_capacity(
    frame,
    block_size: int = BLOCK_SIZE,
    gap: int = GAP,
) -> int:
    """
    Return spatial payload capacity in bits.
    """

    return calculate_capacity(
        frame,
        block_size=block_size,
        gap=gap,
    )


# ==========================================================
# EMBED ONE FRAME
# ==========================================================

def embed_spatial_frame(
    frame,
    payload: str,
    block_size: int = BLOCK_SIZE,
    delta: int = DELTA,
    gap: int = GAP,
):
    """
    Embed a binary packet into one video frame.

    Returns
    -------
    tuple
        (stego_frame, embedded_bits)
    """

    capacity = get_spatial_capacity(
        frame,
        block_size=block_size,
        gap=gap,
    )

    if len(payload) > capacity:
        raise ValueError(
            "Spatial payload exceeds frame capacity.\n"
            f"Payload : {len(payload)} bits\n"
            f"Capacity: {capacity} bits"
        )

    return embed_payload(
        frame,
        payload,
        block_size=block_size,
        delta=delta,
        gap=gap,
    )


# ==========================================================
# CREATE FRAME PACKETS
# ==========================================================

def create_frame_packets(
    payload: str,
):
    """
    Split the complete payload into multi-frame chunks
    and create one packet for each chunk.

    Returns
    -------
    list[str]
        Frame packets.
    """

    chunks = split_payload(
        payload,
        MAX_CHUNK_DATA_BITS,
    )

    if not chunks:
        raise ValueError(
            "Payload cannot be empty."
        )

    total_chunks = len(chunks)

    packets = []

    for index, chunk in enumerate(chunks):

        packet = create_packet(
            chunk_data=chunk,
            total_chunks=total_chunks,
            chunk_index=index,
        )

        packets.append(packet)

    return packets


# ==========================================================
# PARSE FRAME PACKETS
# ==========================================================

def parse_frame_packets(
    packets,
):
    """
    Parse frame packets and reconstruct the original
    binary payload.

    Packets may arrive in any order because each packet
    contains its chunk index.

    Returns
    -------
    str
        Reconstructed binary payload.
    """

    if not packets:
        raise ValueError(
            "No frame packets supplied."
        )

    parsed_packets = [
        parse_packet(packet)
        for packet in packets
    ]

    total_chunks = parsed_packets[0].total_chunks

    if total_chunks != len(parsed_packets):
        raise ValueError(
            "Incorrect number of frame packets.\n"
            f"Expected : {total_chunks}\n"
            f"Received : {len(parsed_packets)}"
        )

    chunks = [None] * total_chunks

    for parsed in parsed_packets:

        if parsed.total_chunks != total_chunks:
            raise ValueError(
                "Frame packet total_chunks mismatch."
            )

        if chunks[parsed.chunk_index] is not None:
            raise ValueError(
                f"Duplicate chunk index: "
                f"{parsed.chunk_index}"
            )

        chunks[
            parsed.chunk_index
        ] = parsed.chunk_data

    if any(
        chunk is None
        for chunk in chunks
    ):
        raise ValueError(
            "Missing frame packet."
        )

    return combine_chunks(
        chunks
    )


# ==========================================================
# WRITE MULTI-FRAME SPATIAL MP4
# ==========================================================

def embed_spatial_video(
    cover_video: Path,
    secret_file: Path,
    key_file: Path,
    output_video: Path,
    block_size: int = BLOCK_SIZE,
    delta: int = DELTA,
    gap: int = GAP,
    adaptive: bool = None,
):
    """
    Create a multi-frame MP4V stego video.

    The encrypted payload is split into frame packets.
    One packet is embedded into each consecutive frame.

    All remaining frames are copied unchanged.

    Returns
    -------
    dict
        Embedding information.
    """

    cover_video = Path(
        cover_video
    )

    secret_file = Path(
        secret_file
    )

    key_file = Path(
        key_file
    )

    output_video = Path(
        output_video
    )

    if not cover_video.exists():
        raise FileNotFoundError(
            f"Cover video not found: "
            f"{cover_video}"
        )

    if not secret_file.exists():
        raise FileNotFoundError(
            f"Secret file not found: "
            f"{secret_file}"
        )

    if not key_file.exists():
        raise FileNotFoundError(
            f"AES key not found: "
            f"{key_file}"
        )

    # ------------------------------------------------------
    # PREPARE REAL ENCRYPTED PAYLOAD
    # ------------------------------------------------------

    encrypted_data = encrypt_file(
        secret_file,
        key_file,
    )

    payload = create_payload_packet(
        encrypted_data
    )

    payload_bits = len(payload)

    # ------------------------------------------------------
    # CREATE FRAME PACKETS
    # ------------------------------------------------------

    packets = create_frame_packets(
        payload
    )

    packet_count = len(packets)

    # ------------------------------------------------------
    # DETERMINE ADAPTIVE MODE
    # ------------------------------------------------------

    if adaptive is None:
        adaptive = EmbeddingConfig.ADAPTIVE_MODE

    # Load AES key for adaptive selection key derivation
    aes_key = load_key(key_file.name) if adaptive else None

    # ------------------------------------------------------
    # OPEN COVER VIDEO
    # ------------------------------------------------------

    cap = cv2.VideoCapture(
        str(cover_video)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open cover video: "
            f"{cover_video}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:
        fps = FPS_DEFAULT

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    frame_count = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    # Pre-compute adaptive capacity if needed
    if adaptive:
        # Read first frame to compute adaptive capacity
        success, first_frame = cap.read()
        if not success:
            cap.release()
            raise RuntimeError("Unable to read first frame for adaptive capacity check")

        # Rewind
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Compute adaptive block pairs for first frame
        try:
            ordered_pairs, _, _ = get_adaptive_block_pairs(
                first_frame,
                aes_key,
                block_size=block_size,
                gap=gap,
                method=EmbeddingConfig.COMPLEXITY_METHOD,
                keep_fraction=EmbeddingConfig.COMPLEXITY_KEEP_FRACTION,
            )
            adaptive_capacity = len(ordered_pairs)
        except Exception as e:
            cap.release()
            raise RuntimeError(f"Adaptive capacity computation failed: {e}")

        if packet_count > frame_count:
            cap.release()
            raise ValueError(
                "Video does not contain enough frames "
                "for the complete payload.\n"
                f"Required frames : {packet_count}\n"
                f"Available frames: {frame_count}"
            )

        # Check each packet fits in adaptive capacity
        for i, packet in enumerate(packets):
            if len(packet) > adaptive_capacity:
                cap.release()
                raise ValueError(
                    "Frame packet exceeds adaptive spatial capacity.\n"
                    f"Packet   : {len(packet)} bits\n"
                    f"Adaptive Capacity: {adaptive_capacity} bits"
                )
    else:
        # Fixed mode capacity check
        if packet_count > frame_count:
            cap.release()
            raise ValueError(
                "Video does not contain enough frames "
                "for the complete payload.\n"
                f"Required frames : {packet_count}\n"
                f"Available frames: {frame_count}"
            )

    # ------------------------------------------------------
    # OUTPUT VIDEO
    # ------------------------------------------------------

    output_video.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(
            *"mp4v"
        ),
        fps,
        (width, height),
    )

    if not writer.isOpened():

        cap.release()

        raise RuntimeError(
            f"Unable to create output video: "
            f"{output_video}"
        )

    # ------------------------------------------------------
    # EMBEDDING
    # ------------------------------------------------------

    embedded_bits = 0
    embedded_frames = 0
    frame_index = 0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            if frame_index < packet_count:

                packet = packets[
                    frame_index
                ]

                if adaptive:
                    # Generate adaptive block pairs for this frame
                    ordered_pairs, _, _ = get_adaptive_block_pairs(
                        frame,
                        aes_key,
                        block_size=block_size,
                        gap=gap,
                        method=EmbeddingConfig.COMPLEXITY_METHOD,
                        keep_fraction=EmbeddingConfig.COMPLEXITY_KEEP_FRACTION,
                    )
                    capacity = len(ordered_pairs)

                    if len(packet) > capacity:
                        raise ValueError(
                            "Frame packet exceeds adaptive spatial capacity.\n"
                            f"Frame    : {frame_index}\n"
                            f"Packet   : {len(packet)} bits\n"
                            f"Capacity : {capacity} bits"
                        )

                    stego_frame, embedded = embed_payload(
                        frame,
                        packet,
                        block_size=block_size,
                        delta=delta,
                        gap=gap,
                        ordered_pairs=ordered_pairs,
                    )
                else:
                    # Fixed mode (baseline)
                    capacity = get_spatial_capacity(
                        frame,
                        block_size=block_size,
                        gap=gap,
                    )

                    if len(packet) > capacity:
                        raise ValueError(
                            "Frame packet exceeds "
                            "spatial capacity.\n"
                            f"Frame    : {frame_index}\n"
                            f"Packet   : {len(packet)} bits\n"
                            f"Capacity : {capacity} bits"
                        )

                    stego_frame, embedded = embed_spatial_frame(
                        frame,
                        packet,
                        block_size=block_size,
                        delta=delta,
                        gap=gap,
                    )

                writer.write(stego_frame)
                embedded_bits += embedded
                embedded_frames += 1

            else:
                writer.write(frame)

            frame_index += 1

    finally:
        cap.release()
        writer.release()

    # ------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------

    expected_bits = sum(
        len(packet)
        for packet in packets
    )

    if embedded_bits != expected_bits:
        raise RuntimeError(
            "Not all frame packet bits were embedded.\n"
            f"Expected: {expected_bits}\n"
            f"Embedded: {embedded_bits}"
        )

    return {
        "payload_bits": payload_bits,
        "embedded_bits": embedded_bits,
        "fps": fps,
        "width": width,
        "height": height,
        "frames": frame_count,
        "packet_count": packet_count,
        "packet_sizes": [
            len(packet)
            for packet in packets
        ],
        "embedded_frames": embedded_frames,
        "output_video": output_video,
        "encrypted_payload": encrypted_data,
        "adaptive_mode": adaptive,
    }


# ==========================================================
# EXTRACT ALL FRAMES
# ==========================================================

def _read_video_frames(
    video_path: Path,
):
    """
    Read every frame from a video.
    """

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open video: "
            f"{video_path}"
        )

    frames = []

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frames.append(
                frame
            )

    finally:

        cap.release()

    if not frames:
        raise RuntimeError(
            f"No frames decoded from: "
            f"{video_path}"
        )

    return frames


# ==========================================================
# EXTRACT ONE SPATIAL PACKET
# ==========================================================

def extract_spatial_payload(
    original_frame,
    received_frame,
    bit_count: int,
    block_size: int = BLOCK_SIZE,
    gap: int = GAP,
):
    """
    Extract a binary payload from one received frame.

    The original cover frame is required because the
    paired-block extractor measures spatial changes
    relative to the original frame.
    """

    return extract_payload(
        original_frame,
        received_frame,
        bit_count,
        block_size=block_size,
        gap=gap,
    )


# ==========================================================
# EXTRACT FRAME PACKET
# ==========================================================

def extract_frame_packet(
    original_frame,
    received_frame,
    block_size: int = BLOCK_SIZE,
    delta: int = DELTA,
    gap: int = GAP,
    ordered_pairs: list = None,
):
    """
    Extract exactly one multi-frame packet.

    The 64-bit header contains the actual chunk length.
    Therefore the extractor first reads the header and then
    extracts exactly HEADER_BITS + chunk_length bits.

    This is required for the final shorter packet.

    Args:
        original_frame: Original cover frame (BGR uint8)
        received_frame: Received stego frame (BGR uint8)
        block_size: Block size in pixels
        delta: Embedding strength
        gap: Gap between paired blocks
        ordered_pairs: Optional pre-computed ordered block pairs for adaptive mode.
                       If None, uses fixed sequential order (baseline mode).
    """

    if ordered_pairs is not None:
        pairs = ordered_pairs
        capacity = len(pairs)
    else:
        capacity = get_spatial_capacity(
            original_frame,
            block_size=block_size,
            gap=gap,
        )

    if capacity < 64:
        raise ValueError(
            "Frame capacity is too small for the 64-bit packet header.\n"
            f"Capacity: {capacity}\n"
            "Required: 64"
        )

    header_bits = extract_payload(
        original_frame,
        received_frame,
        64,
        block_size=block_size,
        gap=gap,
        ordered_pairs=ordered_pairs,
    )

    if len(header_bits) != 64:
        raise ValueError(
            "Unable to extract complete packet header.\n"
            f"Received: {len(header_bits)} bits\n"
            "Required: 64 bits"
        )

    if header_bits[:16] != "1010101011001100":
        raise ValueError("Invalid packet magic.")

    version = int(header_bits[16:24], 2)
    total_chunks = int(header_bits[24:36], 2)
    chunk_index = int(header_bits[36:48], 2)
    chunk_length = int(header_bits[48:64], 2)

    if version != 1:
        raise ValueError(
            "Unsupported packet version.\n"
            f"Version: {version}\n"
            "Expected: 1"
        )

    if total_chunks <= 0:
        raise ValueError("Invalid total_chunks in packet header.")

    if chunk_index >= total_chunks:
        raise ValueError(
            "Invalid chunk_index.\n"
            f"Chunk Index: {chunk_index}\n"
            f"Total Chunks: {total_chunks}"
        )

    if chunk_length <= 0:
        raise ValueError("Invalid chunk_length in packet header.")

    packet_length = 64 + chunk_length

    if packet_length > MAX_FRAME_BITS:
        raise ValueError(
            "Packet exceeds maximum frame packet size.\n"
            f"Packet Length: {packet_length}\n"
            f"Maximum: {MAX_FRAME_BITS}"
        )

    if packet_length > capacity:
        raise ValueError(
            "Packet exceeds spatial frame capacity.\n"
            f"Packet Length: {packet_length}\n"
            f"Capacity: {capacity}"
        )

    packet_bits = extract_payload(
        original_frame,
        received_frame,
        packet_length,
        block_size=block_size,
        gap=gap,
        ordered_pairs=ordered_pairs,
    )

    if len(packet_bits) != packet_length:
        raise ValueError(
            "Extracted packet has incorrect length.\n"
            f"Received: {len(packet_bits)} bits\n"
            f"Expected: {packet_length} bits"
        )

    if packet_bits[:64] != header_bits:
        raise ValueError(
            "Packet header mismatch between header extraction and complete packet extraction."
        )

    return packet_bits


# ==========================================================
# RECOVER SECRET FILE
# ==========================================================

def recover_secret_file(
    original_frames,
    received_frames,
    key_file: Path,
    output_file: Path,
    block_size: int = BLOCK_SIZE,
    delta: int = DELTA,
    gap: int = GAP,
):
    """
    Extract all multi-frame packets, reconstruct the
    payload packet and decrypt the original secret file.

    Returns
    -------
    bytes
        Recovered plaintext data.
    """

    if len(
        original_frames
    ) != len(
        received_frames
    ):
        raise ValueError(
            "Original and received videos "
            "have different frame counts.\n"
            f"Original : {len(original_frames)}\n"
            f"Received : {len(received_frames)}"
        )

    # ------------------------------------------------------
    # FIRST PACKET
    # ------------------------------------------------------

    first_packet_bits = extract_frame_packet(
        original_frames[0],
        received_frames[0],
        block_size=block_size,
        delta=delta,
        gap=gap,
    )

    first_parsed = parse_packet(
        first_packet_bits
    )

    total_chunks = (
        first_parsed.total_chunks
    )

    if total_chunks <= 0:
        raise ValueError(
            "Invalid total chunk count."
        )

    if total_chunks > len(
        original_frames
    ):
        raise ValueError(
            "Stego video does not contain "
            "enough frames for all chunks.\n"
            f"Required: {total_chunks}\n"
            f"Available: {len(original_frames)}"
        )

    packets = [
        first_packet_bits
    ]

    # ------------------------------------------------------
    # REMAINING PACKETS
    # ------------------------------------------------------

    for frame_index in range(
        1,
        total_chunks,
    ):

        packet_bits = extract_frame_packet(
            original_frames[frame_index],
            received_frames[frame_index],
            block_size=block_size,
            delta=delta,
            gap=gap,
        )

        packets.append(
            packet_bits
        )

    # ------------------------------------------------------
    # RECONSTRUCT PAYLOAD
    # ------------------------------------------------------

    payload = parse_frame_packets(
        packets
    )

    # ------------------------------------------------------
    # PARSE ORIGINAL AES PAYLOAD
    # ------------------------------------------------------

    payload_length, encrypted_bits = (
        parse_payload_packet(
            payload
        )
    )

    if payload_length % 8 != 0:

        raise ValueError(
            "Recovered payload length is "
            "not byte-aligned."
        )

    encrypted_data = binary_to_bytes(
        encrypted_bits
    )

    # ------------------------------------------------------
    # AES DECRYPTION
    # ------------------------------------------------------

    recovered_data = decrypt_file(
        encrypted_data,
        Path(key_file),
    )

    # ------------------------------------------------------
    # WRITE RECOVERED FILE
    # ------------------------------------------------------

    output_file = Path(
        output_file
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_file(
        output_file,
        recovered_data,
    )

    return recovered_data


# ==========================================================
# EXTRACT SPATIAL VIDEO
# ==========================================================

def extract_spatial_video_legacy(
    cover_video: Path,
    stego_video: Path,
    key_file: Path,
    output_file: Path,
    payload_bits: int = None,
    block_size: int = BLOCK_SIZE,
    delta: int = DELTA,
    gap: int = GAP,
):
    """
    ORIGINAL all-frames-in-memory implementation, retained
    unchanged for comparison with the streaming
    extract_spatial_video() below.

    Decodes every frame of both videos into memory
    (about 11.9 MB per 1080p frame pair), so peak memory
    grows linearly with video length.

    Recover the secret file from a multi-frame MP4V
    stego video.

    The original cover video is required as the
    extraction reference.

    payload_bits is retained for API compatibility
    with the previous single-frame pipeline.
    """

    cover_video = Path(
        cover_video
    )

    stego_video = Path(
        stego_video
    )

    key_file = Path(
        key_file
    )

    output_file = Path(
        output_file
    )

    if not cover_video.exists():
        raise FileNotFoundError(
            f"Cover video not found: "
            f"{cover_video}"
        )

    if not stego_video.exists():
        raise FileNotFoundError(
            f"Stego video not found: "
            f"{stego_video}"
        )

    if not key_file.exists():
        raise FileNotFoundError(
            f"AES key not found: "
            f"{key_file}"
        )

    original_frames = _read_video_frames(
        cover_video
    )

    received_frames = _read_video_frames(
        stego_video
    )

    recovered_data = recover_secret_file(
        original_frames,
        received_frames,
        key_file,
        output_file,
        block_size=block_size,
        delta=delta,
        gap=gap,
    )

    return {
        "payload_bits": payload_bits,
        "recovered_bytes": len(
            recovered_data
        ),
        "output_file": output_file,
    }


# ==========================================================
# STREAMING EXTRACTION
# ==========================================================

def _open_capture(
    video_path: Path,
):
    """
    Open a video for sequential reading.
    """

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            f"Unable to open video: "
            f"{video_path}"
        )

    return cap


def _drain_frame_count(
    cap,
) -> int:
    """
    Decode (without retrieving) every remaining frame and
    return how many there were. No frame data is kept.
    """

    remaining = 0

    while cap.grab():
        remaining += 1

    return remaining


def recover_secret_file_streaming(
    cover_video: Path,
    stego_video: Path,
    key_file: Path,
    output_file: Path,
    block_size: int = BLOCK_SIZE,
    delta: int = DELTA,
    gap: int = GAP,
    adaptive: bool = None,
):
    """
    Streaming counterpart of recover_secret_file().

    The cover and stego videos are read in lockstep, one
    frame pair at a time. Only the frame pairs that carry
    packets (frame 0 .. total_chunks - 1) are retrieved and
    passed to the unchanged extract_frame_packet(); no frame
    list is ever built, so memory does not grow with video
    length.

    The remaining frames are then decoded with grab() (no
    frame data is kept) only to preserve the original
    check that both videos have the same frame count.

    Args:
        adaptive: Enable adaptive mode. If None, uses EmbeddingConfig.ADAPTIVE_MODE.

    Returns
    -------
    tuple
        (recovered_data, stats) where stats is a dict with
        packets_extracted, frames_read_for_packets and
        frames_scanned_per_video.
    """

    if adaptive is None:
        adaptive = EmbeddingConfig.ADAPTIVE_MODE

    # Load AES key for adaptive selection key derivation
    aes_key = load_key(key_file.name) if adaptive else None

    cover_cap = None
    stego_cap = None

    try:

        cover_cap = _open_capture(
            cover_video
        )

        stego_cap = _open_capture(
            stego_video
        )

        # --------------------------------------------------
        # FIRST FRAME PAIR
        # --------------------------------------------------

        ok_cover, original_frame = cover_cap.read()

        if not ok_cover:
            raise RuntimeError(
                f"No frames decoded from: "
                f"{cover_video}"
            )

        ok_stego, received_frame = stego_cap.read()

        if not ok_stego:
            raise RuntimeError(
                f"No frames decoded from: "
                f"{stego_video}"
            )

        if adaptive:
            ordered_pairs, _, _ = get_adaptive_block_pairs(
                original_frame,
                aes_key,
                block_size=block_size,
                gap=gap,
                method=EmbeddingConfig.COMPLEXITY_METHOD,
                keep_fraction=EmbeddingConfig.COMPLEXITY_KEEP_FRACTION,
            )
        else:
            ordered_pairs = None

        first_packet_bits = extract_frame_packet(
            original_frame,
            received_frame,
            block_size=block_size,
            delta=delta,
            gap=gap,
            ordered_pairs=ordered_pairs,
        )

        first_parsed = parse_packet(
            first_packet_bits
        )

        total_chunks = (
            first_parsed.total_chunks
        )

        if total_chunks <= 0:
            raise ValueError(
                "Invalid total chunk count."
            )

        packets = [
            first_packet_bits
        ]

        frame_index = 1

        # --------------------------------------------------
        # REMAINING PACKET FRAMES (LOCKSTEP)
        # --------------------------------------------------

        while len(packets) < total_chunks:

            ok_cover, original_frame = cover_cap.read()
            ok_stego, received_frame = stego_cap.read()

            if not (ok_cover and ok_stego):

                # One or both videos ended early. Count both
                # videos exactly so the original error
                # messages are reproduced.
                read_so_far = len(packets)

                cover_total = read_so_far

                if ok_cover:
                    cover_total += (
                        1 + _drain_frame_count(cover_cap)
                    )

                stego_total = read_so_far

                if ok_stego:
                    stego_total += (
                        1 + _drain_frame_count(stego_cap)
                    )

                if cover_total != stego_total:
                    raise ValueError(
                        "Original and received videos "
                        "have different frame counts.\n"
                        f"Original : {cover_total}\n"
                        f"Received : {stego_total}"
                    )

                raise ValueError(
                    "Stego video does not contain "
                    "enough frames for all chunks.\n"
                    f"Required: {total_chunks}\n"
                    f"Available: {cover_total}"
                )

            if adaptive:
                ordered_pairs, _, _ = get_adaptive_block_pairs(
                    original_frame,
                    aes_key,
                    block_size=block_size,
                    gap=gap,
                    method=EmbeddingConfig.COMPLEXITY_METHOD,
                    keep_fraction=EmbeddingConfig.COMPLEXITY_KEEP_FRACTION,
                )
            else:
                ordered_pairs = None

            packets.append(
                extract_frame_packet(
                    original_frame,
                    received_frame,
                    block_size=block_size,
                    delta=delta,
                    gap=gap,
                    ordered_pairs=ordered_pairs,
                )
            )

            frame_index += 1

        # Release the last frame pair before the drain.
        original_frame = None
        received_frame = None

        # --------------------------------------------------
        # FRAME-COUNT CHECK (NO FRAMES RETAINED)
        # --------------------------------------------------

        cover_total = total_chunks + _drain_frame_count(
            cover_cap
        )

        stego_total = total_chunks + _drain_frame_count(
            stego_cap
        )

        if cover_total != stego_total:
            raise ValueError(
                "Original and received videos "
                "have different frame counts.\n"
                f"Original : {cover_total}\n"
                f"Received : {stego_total}"
            )

    finally:

        if cover_cap is not None:
            cover_cap.release()

        if stego_cap is not None:
            stego_cap.release()

    # ------------------------------------------------------
    # RECONSTRUCT PAYLOAD (UNCHANGED LOGIC)
    # ------------------------------------------------------

    payload = parse_frame_packets(
        packets
    )

    payload_length, encrypted_bits = (
        parse_payload_packet(
            payload
        )
    )

    if payload_length % 8 != 0:

        raise ValueError(
            "Recovered payload length is "
            "not byte-aligned."
        )

    encrypted_data = binary_to_bytes(
        encrypted_bits
    )

    recovered_data = decrypt_file(
        encrypted_data,
        Path(key_file),
    )

    output_file = Path(
        output_file
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_file(
        output_file,
        recovered_data,
    )

    stats = {
        "packets_extracted": len(packets),
        "frames_read_for_packets": total_chunks,
        "frames_scanned_per_video": cover_total,
    }

    return recovered_data, stats


def extract_spatial_video(
    cover_video: Path,
    stego_video: Path,
    key_file: Path,
    output_file: Path,
    payload_bits: int = None,
    block_size: int = BLOCK_SIZE,
    delta: int = DELTA,
    gap: int = GAP,
    adaptive: bool = None,
):
    """
    Recover the secret file from a multi-frame MP4V
    stego video using streaming (frame-by-frame) extraction.

    The original cover video is required as the
    extraction reference.

    Same signature and same recovered result as the
    original implementation (kept as
    extract_spatial_video_legacy), but the videos are read
    in lockstep and only the frames that carry packets are
    held in memory, one pair at a time.

    payload_bits is retained for API compatibility
    with the previous single-frame pipeline.
    """

    cover_video = Path(
        cover_video
    )

    stego_video = Path(
        stego_video
    )

    key_file = Path(
        key_file
    )

    output_file = Path(
        output_file
    )

    if not cover_video.exists():
        raise FileNotFoundError(
            f"Cover video not found: "
            f"{cover_video}"
        )

    if not stego_video.exists():
        raise FileNotFoundError(
            f"Stego video not found: "
            f"{stego_video}"
        )

    if not key_file.exists():
        raise FileNotFoundError(
            f"AES key not found: "
            f"{key_file}"
        )

    recovered_data, stats = recover_secret_file_streaming(
        cover_video,
        stego_video,
        key_file,
        output_file,
        block_size=block_size,
        delta=delta,
        gap=gap,
        adaptive=adaptive,
    )

    return {
        "payload_bits": payload_bits,
        "recovered_bytes": len(
            recovered_data
        ),
        "output_file": output_file,
        "adaptive_mode": adaptive if adaptive is not None else EmbeddingConfig.ADAPTIVE_MODE,
        **stats,
    }


# ==========================================================
# MODULE TEST
# ==========================================================

if __name__ == "__main__":

    print("=" * 70)
    print(
        "StegaFusion Spatial Multi-Frame MP4 Video Pipeline"
    )
    print("=" * 70)

    print()
    print(
        "Module loaded successfully."
    )

    print()
    print(
        "Configuration:"
    )

    print(
        f"Block Size          : {BLOCK_SIZE}"
    )

    print(
        f"Gap                 : {GAP}"
    )

    print(
        f"Delta               : {DELTA}"
    )

    print(
        f"Maximum Frame Bits  : {MAX_FRAME_BITS}"
    )

    print(
        f"Maximum Chunk Bits  : {MAX_CHUNK_DATA_BITS}"
    )

    print()
    print(
        "Spatial multi-frame MP4 pipeline ready."
    )