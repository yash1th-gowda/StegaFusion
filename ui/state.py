"""UI state model, formatting helpers and error classification.

Nothing here implements steganography, cryptography, metrics or integrity
checking. Values are only stored/formatted; they are always produced by the
production pipeline and the shared integrity module (or by UI-side wall-clock
timing around them).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from modules.integrity import sha256_file, verify_files

NOT_MEASURED = "Not measured"


class Phase(Enum):
    READY = "READY"
    PREPARING = "PREPARING"
    PROCESSING = "PROCESSING"
    VERIFYING = "VERIFYING"
    COMPLETE = "COMPLETE"      # a step finished; integrity not (yet) confirmed
    SUCCESS = "SUCCESS"        # integrity confirmed (byte-for-byte AND SHA-256)
    FAILED = "FAILED"


@dataclass
class UiError:
    title: str
    explanation: str
    detail: str = ""
    action: str = ""
    kind: str = "runtime"      # "runtime" | "capacity" | "input"
    facts: list = field(default_factory=list)   # [(label, value), ...]


@dataclass
class EmbeddingState:
    status: Phase = Phase.READY
    capacity: Any = None                 # CapacityReport from the production analyzer
    secret_size: Optional[int] = None
    payload_bits: Optional[int] = None
    packet_count: Optional[int] = None
    packet_sizes: Optional[list] = None
    embedded_bits: Optional[int] = None
    embedded_frames: Optional[int] = None
    video_frames: Optional[int] = None
    output_path: Optional[Path] = None
    encrypted_payload: Optional[bytes] = None   # exact IV + ciphertext returned by production
    error: Optional[UiError] = None


@dataclass
class ExtractionState:
    status: Phase = Phase.READY
    recovered_size: Optional[int] = None
    output_path: Optional[Path] = None
    error: Optional[UiError] = None


@dataclass
class VerificationState:
    original_available: bool = False
    byte_match: Optional[bool] = None
    sha256_match: Optional[bool] = None
    original_size: Optional[int] = None
    recovered_size: Optional[int] = None
    original_sha256: Optional[str] = None
    recovered_sha256: Optional[str] = None
    first_mismatch: Optional[int] = None

    @property
    def passed(self) -> bool:
        return bool(self.original_available and self.byte_match is True
                    and self.sha256_match is True)


@dataclass
class MetricsState:
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    mse: Optional[float] = None
    ber: Optional[float] = None          # not exposed by the production code
    embed_s: Optional[float] = None
    extract_s: Optional[float] = None
    verify_s: Optional[float] = None


@dataclass
class SessionState:
    embedding: EmbeddingState = field(default_factory=EmbeddingState)
    extraction: ExtractionState = field(default_factory=ExtractionState)
    verification: VerificationState = field(default_factory=VerificationState)
    metrics: MetricsState = field(default_factory=MetricsState)
    original_bytes: Optional[bytes] = None   # exact secret bytes of the last embed
    stego_path: Optional[Path] = None


# ---- Verification (delegated to the shared production integrity module) -----
def verify_recovery(original_file: Optional[Path], recovered_file: Path) -> VerificationState:
    """Map modules.integrity results into the UI's VerificationState.

    With no original, nothing is compared: only the recovered file's size and
    SHA-256 are reported, and `passed` stays False.
    """
    recovered_file = Path(recovered_file)
    if original_file is None:
        return VerificationState(original_available=False,
                                 recovered_size=recovered_file.stat().st_size,
                                 recovered_sha256=sha256_file(recovered_file))
    result = verify_files(Path(original_file), recovered_file)
    return VerificationState(
        original_available=True,
        byte_match=bool(result.byte_match),
        sha256_match=bool(result.sha256_match),
        original_size=result.original_size,
        recovered_size=result.recovered_size,
        original_sha256=result.original_sha256,
        recovered_sha256=result.recovered_sha256,
        # IntegrityResult has no mismatch offset; the UI does not recompute one.
        first_mismatch=None,
    )


# ---- Formatting -------------------------------------------------------------
def fmt_bytes(v: Optional[int]) -> str:
    return NOT_MEASURED if v is None else f"{v:,} bytes"


def fmt_bits(v: Optional[int]) -> str:
    return NOT_MEASURED if v is None else f"{v:,} bits"


def fmt_count(v: Optional[int]) -> str:
    return NOT_MEASURED if v is None else f"{v:,}"


def fmt_seconds(v: Optional[float]) -> str:
    return NOT_MEASURED if v is None else f"{v:.2f} s"


def fmt_psnr(v: Optional[float]) -> str:
    if v is None:
        return NOT_MEASURED
    return "Identical" if math.isinf(v) else f"{v:.2f} dB"


def fmt_mse(v: Optional[float]) -> str:
    return NOT_MEASURED if v is None else f"{v:.4f}"


def fmt_ssim(v: Optional[float]) -> str:
    return NOT_MEASURED if v is None else f"{v:.4f}"


def hex_dump(data: bytes, max_bytes: int = 256, width: int = 16) -> str:
    """Readable hex rows ('offset  xx xx ...'), truncated for large payloads."""
    shown = data[:max_bytes]
    rows = [f"{offset:04x}  {shown[offset:offset + width].hex(' ')}"
            for offset in range(0, len(shown), width)]
    if len(data) > max_bytes:
        rows.append(f"… {len(data) - max_bytes:,} more bytes not shown")
    return "\n".join(rows)


# ---- Error presentation -----------------------------------------------------
def capacity_exceeded_error(required: int, available: int) -> UiError:
    return UiError(
        title="CAPACITY EXCEEDED",
        explanation=("Payload exceeds available video capacity. "
                     "The payload cannot be safely embedded into this video."),
        action="Choose a longer cover video or a smaller secret.",
        kind="capacity",
        facts=[("Required frames", f"{required:,}"), ("Available frames", f"{available:,}")],
    )


def classify_error(exc: BaseException) -> UiError:
    """Turn an exception into a user-facing message; keep the raw text as detail."""
    text = str(exc)
    low = text.lower()
    detail = f"{type(exc).__name__}: {text}"

    if isinstance(exc, FileNotFoundError):
        return UiError("FILE NOT FOUND", "A required input file could not be found.",
                       detail, "Check the selected cover video, secret file and AES key.")
    if isinstance(exc, MemoryError):
        return UiError("OUT OF MEMORY",
                       "The operation needs more memory than is available.",
                       detail, "Use a shorter or lower-resolution video, or close other applications.")
    if "required frames" in low and "available frames" in low:
        return UiError("CAPACITY EXCEEDED",
                       "Payload exceeds available video capacity. "
                       "The payload cannot be safely embedded into this video.",
                       text, "Choose a longer cover video or a smaller secret.", kind="capacity")
    if "padding is incorrect" in low or "invalid aes-256 key" in low or "payload is too small" in low:
        return UiError("DECRYPTION FAILED",
                       "The recovered data could not be decrypted. The AES key is probably "
                       "not the one used for embedding.",
                       detail, "Select the key that was used when the secret was embedded.")
    if any(s in low for s in ("magic", "frame packet", "chunk", "packet")):
        return UiError("HIDDEN DATA COULD NOT BE RECONSTRUCTED",
                       "No valid StegaFusion packets were found when comparing the stego video "
                       "with this cover video.",
                       detail, "Confirm the cover is the exact original used during embedding "
                               "and that the stego video was produced by StegaFusion.")
    if any(s in low for s in ("unable to open", "could not open", "no frames", "cannot open")):
        return UiError("VIDEO COULD NOT BE READ", "A video file could not be opened or decoded.",
                       detail, "Check that the file is a valid video.")
    return UiError("UNEXPECTED ERROR",
                   "An unexpected error occurred. The technical details were written to the console log.",
                   detail, "Retry the operation; if it persists, share the technical detail.")
