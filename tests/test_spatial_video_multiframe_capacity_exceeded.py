"""
StegaFusion Multi-Frame Spatial MP4 Capacity-Exceeded Test

Confirms that the production embedding pipeline refuses to
embed a payload that does not fit inside the available video
frames, rather than silently truncating or corrupting data.

Known configuration (see project_status.txt):

    32 KB secret requires 373 frames.
    sample.mp4 (short cover video) has 197 frames.
    197 < 373, so embedding must be refused.

Expected behavior:

    embed_spatial_video() raises ValueError
    No output video is created
    The error message names the required and available frame
    counts, so the failure is explainable rather than silent.

This is a correctness/safety test, not a capacity-limit
diagnostic: it pins the known-good failure as a regression
so capacity checking cannot silently regress into either
a crash with an unhelpful error, or worse, a truncated
"successful" embedding.

No production steganography algorithm is modified.
"""

from pathlib import Path

from modules.pipeline.spatial_video_pipeline import (
    embed_spatial_video,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

COVER_VIDEO = Path(
    "input/cover_video/sample.mp4"
)

SECRET_FILE = Path(
    "input/secret_data/scalability_test/secret_32kb.bin"
)

KEY_FILE = Path(
    "input/keys/test_aes_key.bin"
)

OUTPUT_DIR = Path(
    "output/video_spatial_multiframe_capacity_exceeded"
)

OUTPUT_VIDEO = (
    OUTPUT_DIR / "should_not_be_created.mp4"
)

DELTA = 5


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 70)
    print(
        "StegaFusion CAPACITY-EXCEEDED REGRESSION TEST"
    )
    print("=" * 70)

    print()
    print("## INPUT VALIDATION")

    for name, path in (
        ("Cover Video", COVER_VIDEO),
        ("Secret File", SECRET_FILE),
        ("AES Key", KEY_FILE),
    ):

        if not path.exists():

            raise FileNotFoundError(
                f"{name} not found: {path}"
            )

        print(f"{name:<15}: {path}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if OUTPUT_VIDEO.exists():
        OUTPUT_VIDEO.unlink()

    # ------------------------------------------------------
    # ATTEMPT EMBEDDING — THIS MUST FAIL
    # ------------------------------------------------------

    print()
    print("## ATTEMPTING EMBEDDING (EXPECTED TO FAIL)")

    embedding_raised = False

    try:

        embed_spatial_video(
            cover_video=COVER_VIDEO,
            secret_file=SECRET_FILE,
            key_file=KEY_FILE,
            output_video=OUTPUT_VIDEO,
            delta=DELTA,
        )

    except ValueError as exc:

        embedding_raised = True

        print()
        print("Embedding raised ValueError as expected.")
        print(f"Exception: {exc}")

        message = str(exc)

        if "Required frames" not in message:

            raise RuntimeError(
                "ValueError was raised, but the message does "
                "not name the required frame count. The "
                "failure must stay explainable, not just "
                "an exception."
            )

        if "Available frames" not in message:

            raise RuntimeError(
                "ValueError was raised, but the message does "
                "not name the available frame count."
            )

    # ------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------

    print()
    print("## RESULT VALIDATION")

    if not embedding_raised:

        print()
        print("RESULT: FAIL")
        print(
            "Embedding completed without raising, despite the "
            "payload exceeding the video's frame capacity. "
            "This would mean the pipeline either silently "
            "truncated the payload or produced an unrecoverable "
            "stego video without telling the caller."
        )

        raise SystemExit(1)

    print("Embedding correctly refused : PASS")

    if OUTPUT_VIDEO.exists():

        print()
        print("WARNING:")
        print(
            "A stego video file was written despite the "
            "embedding failure. Removing it."
        )

        OUTPUT_VIDEO.unlink()

        raise RuntimeError(
            "embed_spatial_video() raised as expected, but "
            "still left a partial/invalid output video on "
            "disk. The pipeline must not write output after "
            "a capacity failure."
        )

    print("No partial output video written : PASS")

    print()
    print("=" * 70)
    print(
        "RESULT: CAPACITY-EXCEEDED PAYLOAD WAS SAFELY REJECTED."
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
