"""
StegaFusion Multi-Frame Spatial MP4 Repeated Encode/Decode Test

Runs the production pipeline through TWO full encode/decode
cycles in sequence:

    Cycle 1:
        secret.bin
            -> embed_spatial_video()
            -> stego_1.mp4
            -> extract_spatial_video()
            -> recovered_1.bin

    Cycle 2:
        recovered_1.bin  (used as the secret for this cycle)
            -> embed_spatial_video()
            -> stego_2.mp4
            -> extract_spatial_video()
            -> recovered_2.bin

Every cycle must independently satisfy:

    original bytes == recovered bytes
    SHA-256(original) == SHA-256(recovered)

This test exists because a pipeline can pass a single
encode/decode test while still accumulating state, leaking a
temp file, or depending on something about the specific
original secret file that would not hold for an arbitrary
byte stream (such as the recovered output of a previous
cycle). Two independent cycles make that class of bug visible.

No production steganography algorithm is modified.
"""

from pathlib import Path
import hashlib

from modules.pipeline.spatial_video_pipeline import (
    embed_spatial_video,
    extract_spatial_video,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

COVER_VIDEO = Path(
    "input/cover_video/sample_long.mp4"
)

ORIGINAL_SECRET = Path(
    "input/secret_data/scalability_test/secret_4kb.bin"
)

KEY_FILE = Path(
    "input/keys/test_aes_key.bin"
)

OUTPUT_DIR = Path(
    "output/video_spatial_multiframe_repeated_cycle"
)

DELTA = 5


# ==========================================================
# SHA-256
# ==========================================================

def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


# ==========================================================
# ONE CYCLE
# ==========================================================

def run_cycle(
    cycle_number: int,
    secret_file: Path,
):
    """
    Run one full embed -> extract cycle and verify exact
    recovery for this cycle.

    Returns the recovered file path, so the caller can feed
    it into the next cycle as that cycle's secret.
    """

    print()
    print("=" * 70)
    print(f"CYCLE {cycle_number}")
    print("=" * 70)

    cycle_dir = (
        OUTPUT_DIR / f"cycle_{cycle_number}"
    )

    cycle_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    stego_video = cycle_dir / "stego.mp4"

    recovered_file = (
        cycle_dir / "recovered.bin"
    )

    original_size = secret_file.stat().st_size

    original_hash = sha256_file(secret_file)

    print(
        f"Secret File   : {secret_file}"
    )

    print(
        f"Secret Size   : {original_size} bytes"
    )

    print(
        f"Secret SHA-256: {original_hash}"
    )

    # ------------------------------------------------------
    # EMBED
    # ------------------------------------------------------

    embedding = embed_spatial_video(
        cover_video=COVER_VIDEO,
        secret_file=secret_file,
        key_file=KEY_FILE,
        output_video=stego_video,
        delta=DELTA,
    )

    print()
    print(
        f"Packet Count    : {embedding['packet_count']}"
    )

    print(
        f"Embedded Frames : {embedding['embedded_frames']}"
    )

    if not stego_video.exists():

        raise RuntimeError(
            f"Cycle {cycle_number}: stego video was not "
            f"created."
        )

    # ------------------------------------------------------
    # EXTRACT
    # ------------------------------------------------------

    extract_spatial_video(
        cover_video=COVER_VIDEO,
        stego_video=stego_video,
        key_file=KEY_FILE,
        output_file=recovered_file,
        delta=DELTA,
    )

    if not recovered_file.exists():

        raise RuntimeError(
            f"Cycle {cycle_number}: recovered file was not "
            f"created."
        )

    # ------------------------------------------------------
    # VERIFY THIS CYCLE
    # ------------------------------------------------------

    recovered_size = (
        recovered_file.stat().st_size
    )

    recovered_hash = sha256_file(
        recovered_file
    )

    byte_match = (
        secret_file.read_bytes()
        == recovered_file.read_bytes()
    )

    hash_match = (
        original_hash == recovered_hash
    )

    print()
    print(
        f"Recovered Size  : {recovered_size} bytes"
    )

    print(
        f"Recovered SHA-256: {recovered_hash}"
    )

    print(
        f"Byte Match      : "
        f"{'TRUE' if byte_match else 'FALSE'}"
    )

    print(
        f"SHA-256 Match   : "
        f"{'TRUE' if hash_match else 'FALSE'}"
    )

    if not (
        original_size == recovered_size
        and byte_match
        and hash_match
    ):

        raise RuntimeError(
            f"Cycle {cycle_number} FAILED exact-recovery "
            f"verification."
        )

    print()
    print(f"Cycle {cycle_number} : PASS")

    return recovered_file


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 70)
    print(
        "StegaFusion REPEATED ENCODE/DECODE CYCLE TEST"
    )
    print("=" * 70)

    print()
    print("## INPUT VALIDATION")

    for name, path in (
        ("Cover Video", COVER_VIDEO),
        ("Original Secret", ORIGINAL_SECRET),
        ("AES Key", KEY_FILE),
    ):

        if not path.exists():

            raise FileNotFoundError(
                f"{name} not found: {path}"
            )

        print(f"{name:<16}: {path}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------
    # CYCLE 1 — the original secret
    # ------------------------------------------------------

    recovered_1 = run_cycle(
        cycle_number=1,
        secret_file=ORIGINAL_SECRET,
    )

    # ------------------------------------------------------
    # CYCLE 2 — the recovered output of cycle 1, re-embedded
    # ------------------------------------------------------

    recovered_2 = run_cycle(
        cycle_number=2,
        secret_file=recovered_1,
    )

    # ------------------------------------------------------
    # FINAL CROSS-CHECK
    # ------------------------------------------------------

    print()
    print("=" * 70)
    print("FINAL CROSS-CHECK")
    print("=" * 70)

    original_hash = sha256_file(ORIGINAL_SECRET)

    final_hash = sha256_file(recovered_2)

    end_to_end_match = (
        original_hash == final_hash
    )

    print()
    print(
        f"Original Secret SHA-256 : {original_hash}"
    )

    print(
        f"Final Recovered SHA-256 : {final_hash}"
    )

    print(
        f"End-to-End Match (2 cycles) : "
        f"{'TRUE' if end_to_end_match else 'FALSE'}"
    )

    if not end_to_end_match:

        raise RuntimeError(
            "The original secret does not match the result "
            "of two chained encode/decode cycles."
        )

    print()
    print("=" * 70)
    print(
        "RESULT: TWO REPEATED ENCODE/DECODE CYCLES PRODUCED "
        "EXACT RECOVERY."
    )
    print("=" * 70)

    print()
    print(
        "No production spatial embedding algorithm was modified."
    )


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    main()
