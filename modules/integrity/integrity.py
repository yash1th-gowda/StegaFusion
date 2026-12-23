from dataclasses import dataclass
from pathlib import Path
import hashlib


CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class IntegrityResult:
    original_size: int
    recovered_size: int
    byte_match: bool
    original_sha256: str
    recovered_sha256: str
    sha256_match: bool

    @property
    def passed(self) -> bool:
        return self.byte_match and self.sha256_match


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file using streaming reads."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        while True:
            chunk = file.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)

    return digest.hexdigest()


def verify_files(original_file: Path, recovered_file: Path) -> IntegrityResult:
    """Compare two files byte-for-byte and by SHA-256 using streaming reads."""
    original_path = Path(original_file)
    recovered_path = Path(recovered_file)

    original_size = original_path.stat().st_size
    recovered_size = recovered_path.stat().st_size

    byte_match = original_size == recovered_size

    if byte_match:
        with (
            original_path.open("rb") as original,
            recovered_path.open("rb") as recovered,
        ):
            while True:
                original_chunk = original.read(CHUNK_SIZE)
                recovered_chunk = recovered.read(CHUNK_SIZE)

                if original_chunk != recovered_chunk:
                    byte_match = False
                    break

                if not original_chunk:
                    break

    original_hash = sha256_file(original_path)
    recovered_hash = sha256_file(recovered_path)

    return IntegrityResult(
        original_size=original_size,
        recovered_size=recovered_size,
        byte_match=byte_match,
        original_sha256=original_hash,
        recovered_sha256=recovered_hash,
        sha256_match=original_hash == recovered_hash,
    )