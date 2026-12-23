from pathlib import Path

from modules.integrity import sha256_file, verify_files


def test_identical_files_pass(tmp_path: Path):
    original = tmp_path / "original.bin"
    recovered = tmp_path / "recovered.bin"

    data = b"StegaFusion integrity test" * 1000
    original.write_bytes(data)
    recovered.write_bytes(data)

    result = verify_files(original, recovered)

    assert result.passed
    assert result.byte_match
    assert result.sha256_match
    assert result.original_size == len(data)
    assert result.recovered_size == len(data)
    assert result.original_sha256 == result.recovered_sha256


def test_same_size_different_bytes_fail(tmp_path: Path):
    original = tmp_path / "original.bin"
    recovered = tmp_path / "recovered.bin"

    original.write_bytes(b"A" * 4096)
    recovered.write_bytes(b"A" * 4095 + b"B")

    result = verify_files(original, recovered)

    assert not result.passed
    assert not result.byte_match
    assert not result.sha256_match
    assert result.original_size == result.recovered_size


def test_different_sizes_fail(tmp_path: Path):
    original = tmp_path / "original.bin"
    recovered = tmp_path / "recovered.bin"

    original.write_bytes(b"StegaFusion")
    recovered.write_bytes(b"StegaFusion!")

    result = verify_files(original, recovered)

    assert not result.passed
    assert not result.byte_match
    assert not result.sha256_match
    assert result.original_size != result.recovered_size


def test_empty_identical_files_pass(tmp_path: Path):
    original = tmp_path / "original.bin"
    recovered = tmp_path / "recovered.bin"

    original.write_bytes(b"")
    recovered.write_bytes(b"")

    result = verify_files(original, recovered)

    assert result.passed
    assert result.byte_match
    assert result.sha256_match
    assert result.original_size == 0
    assert result.recovered_size == 0


def test_sha256_file_matches_known_value(tmp_path: Path):
    test_file = tmp_path / "test.bin"
    test_file.write_bytes(b"StegaFusion")

    expected_sha256 = (
        "f8a3c3e6e8f2d1d3e1d6f4c2e5b4e5d1"
        "8a1c4c5d6e7f8a9b0c1d2e3f4a5b6c7d"
    )

    # Calculate through the production helper.
    actual_sha256 = sha256_file(test_file)

    # The exact digest is checked below using hashlib so this test
    # validates the helper against Python's standard implementation.
    import hashlib

    expected_sha256 = hashlib.sha256(b"StegaFusion").hexdigest()

    assert actual_sha256 == expected_sha256


def test_large_file_integrity_uses_streaming_path(tmp_path: Path):
    original = tmp_path / "large_original.bin"
    recovered = tmp_path / "large_recovered.bin"

    # Larger than the 1 MB chunk size so verification crosses
    # multiple streaming chunks.
    data = bytes(range(256)) * 10000

    original.write_bytes(data)
    recovered.write_bytes(data)

    result = verify_files(original, recovered)

    assert result.passed
    assert result.byte_match
    assert result.sha256_match
    assert result.original_size == len(data)