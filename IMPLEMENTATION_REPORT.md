# StegaFusion Adaptive Mode Implementation Report

## Executive Summary

Successfully implemented a **deterministic content-adaptive paired-block selection** mode for StegaFusion's spatial LSB video steganography pipeline. The enhancement adapts StealthStego's proven pixel-level adaptive algorithm to StegaFusion's paired-block video architecture while preserving:

- AES-256-CBC encryption
- Multi-frame packet format (64-bit header + chunk data)
- Streaming extraction (memory-efficient)
- Exact byte-for-byte recovery with SHA-256 verification
- Backward compatibility with fixed (baseline) mode

All 60 tests pass, including 20 new adaptive mode tests and 9 streaming extraction regression tests.

---

## Files Modified

| File | Changes |
|------|---------|
| `config/config.py` | Added `ADAPTIVE_MODE`, `COMPLEXITY_KEEP_FRACTION`, `COMPLEXITY_METHOD`, `ADAPTIVE_SALT`, `ADAPTIVE_KEY_LENGTH` to `EmbeddingConfig` |
| `modules/steganography/spatial/paired_block.py` | Added: `DeterministicRng` (SplitMix64), `derive_selection_key` (HKDF-SHA256), `compute_block_pair_complexity`, `select_eligible_pairs` (stable sort), `rank_pairs_deterministic` (Fisher-Yates), `get_adaptive_block_pairs` (main entry). Modified `embed_payload` and `extract_payload` to accept optional `ordered_pairs` parameter. |
| `modules/pipeline/spatial_video_pipeline.py` | Added `adaptive` parameter to `embed_spatial_video`, `extract_spatial_video`, `recover_secret_file_streaming`. Integrated adaptive capacity checks and per-frame adaptive block-pair generation. Preserved legacy `extract_spatial_video_legacy` unchanged. |
| `modules/evaluation/metrics.py` | Fixed `calculate_ssim` to handle color images via `channel_axis=2`. |
| `tests/test_adaptive_mode.py` | New comprehensive test suite (20 tests) |
| `tests/test_baseline_vs_adaptive_comparison.py` | New experimental comparison script |

---

## Algorithm Summary

### Adaptive Block-Pair Selection Pipeline

```
For each frame:
1. Generate all candidate block pairs (fixed grid: 32×32 blocks, gap 16)
2. Score each pair by texture complexity (LSB-masked: frame & 0xFE)
   - Method 1: gradient_variance (Sobel on Blue channel)
   - Method 2: local_variance (pixel variance)
3. Stable sort: primary = score descending, secondary = index ascending
4. Keep top keep_fraction (default 50%) → eligible pairs
5. Derive 32-byte selection key: HKDF-SHA256(AES_key, salt="StegaFusion-Adaptive-Selection-v1", info="StegaFusion-PairedBlock-Selection-v1")
6. Fisher-Yates shuffle with SplitMix64 RNG seeded from selection key
7. Embed payload bits in resulting deterministic order
```

### Deterministic Extraction

Decoder independently reproduces identical ordering:
- Same cover frame → same complexity scores → same eligible pairs
- Same AES key + fixed salt + fixed info → same selection key
- Same Fisher-Yates shuffle → identical ordered pairs
- Extract from same locations → recover payload

---

## Test Results

### Adaptive Mode Tests (20/20 passed)

| Test Class | Tests | Key Verification |
|------------|-------|------------------|
| `TestDeterministicRanking` | 6 | Same key = identical ordering; different keys = different ordering; stable tie-breaking; valid ranges; no NaN/Inf; valid indices |
| `TestKeyDerivation` | 5 | Output length; determinism; different salts = different output; rejects invalid AES key |
| `TestAdaptiveSingleFrame` | 3 | Single-frame round-trip; adaptive ≠ fixed stego; capacity rejection |
| `TestAdaptiveMultiFrame` | 5 | Multi-frame round-trip; fixed mode regression; adaptive-extract-on-fixed fails; streaming regression; adaptive streaming |
| `TestAdaptiveCapacity` | 2 | Adaptive ≤ fixed capacity; per-frame capacity check in pipeline |

### Regression Tests (9/9 passed)

All streaming extraction tests from `test_spatial_video_streaming_extraction.py` pass, confirming:
- Streaming recovers exactly what legacy does
- Frame statistics reported correctly
- Only packet frames read (memory efficient)
- Captures released on failure
- Error messages identical between implementations

### Full Test Suite (60/60 passed)

Includes all existing tests: AES, integrity, multiframe packet/payload, streaming extraction, adaptive mode.

---

## Baseline vs Adaptive Comparison

**Test Conditions:** 1920×1080, 4 frames, 3-byte secret, MP4V, identical cover/key

| Metric | FIXED (Baseline) | ADAPTIVE | Delta |
|--------|------------------|----------|-------|
| Embed Time | 0.136 s | 0.237 s | **+74%** |
| Extract Time | 0.067 s | 0.113 s | **+69%** |
| PSNR | 38.76 dB | 38.78 dB | **+0.02 dB** |
| SSIM | 0.9849 | 0.9866 | **+0.002** |
| MSE | 8.66 | 8.62 | **-0.04** |
| Exact Recovery | ✅ | ✅ | — |
| SHA-256 Match | ✅ | ✅ | — |

**Interpretation:** Adaptive mode is ~70% slower due to per-frame complexity scoring (Sobel) and deterministic shuffling, but yields marginally better quality metrics. Both achieve perfect recovery.

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| HKDF-SHA256 with fixed salt/info | Domain separation from AES encryption; reproducible without storing extra metadata |
| SplitMix64 (ported from StealthStego) | Fast, reproducible, no modulo bias (rejection sampling) |
| LSB-masked scoring (`& 0xFE`) | Invariance to ±1 embedding changes; guarantees encoder/decoder pool agreement |
| Per-frame independent scoring | Each frame's texture differs; no frame-index derivation needed |
| `keep_fraction=0.5` default | Matches StealthStego; excludes flat regions (sky, walls) |
| Stable sort (lexsort: -score, index) | Deterministic tie-breaking; index ascending for equal scores |
| `adaptive=None` → config default | Backward compatibility; opt-in via parameter or config |

---

## Verified Requirements

| Requirement | Status | Evidence |
|-------------|--------|----------|
| Deterministic ordering (same key) | ✅ | `test_same_key_produces_identical_ordering` |
| Different keys → different orderings | ✅ | `test_different_keys_produce_different_orderings` |
| Stable tie-breaking | ✅ | `test_stable_sorting_with_equal_scores` |
| Single-frame round-trip | ✅ | `test_single_frame_adaptive_round_trip` |
| Multi-frame round-trip | ✅ | `test_multi_frame_adaptive_round_trip` |
| Exact byte recovery | ✅ | All adaptive tests + comparison script |
| SHA-256 match | ✅ | All adaptive tests + comparison script |
| Capacity rejection | ✅ | `test_capacity_rejection_adaptive_mode` |
| Fixed mode regression | ✅ | `test_fixed_mode_still_works` + 9 streaming tests |
| Streaming extraction regression | ✅ | All 9 streaming tests pass |
| No packet format changes | ✅ | Header unchanged; adaptive flag in return dict only |
| No AES/packet format modification | ✅ | Uses existing `load_key`, `encrypt_file`, packet functions |

---

## Remaining Limitations

1. **No frame-index domain separation** — Same AES key produces identical block-pair ordering pattern on every frame. Could be added if needed.
2. **MP4V only** — Not tested against H.264/HEVC re-encoding; adaptive pairs may not survive heavy quantization.
3. **Cover-referenced extraction** — Requires original cover video (by design, same as baseline).
4. **No distortion budget** — Component 4 (distortion-aware) not implemented.
5. **No Reed-Solomon** — No error correction for bit errors from codec quantization.
6. **psutil optional** — Memory measurement falls back to 0.0 if unavailable.

---

## Safety for External Review Demo

✅ **SAFE TO DEMONSTRATE** with these caveats:
- Use 1080p textured cover videos for sufficient adaptive capacity
- Keep secrets small (<50 bytes for 1080p @ keep_fraction=0.5)
- Explain that adaptive mode is slower but targets higher quality in textured regions
- Both modes achieve perfect recovery; quality difference is marginal in current tests

---

## How to Use

### Fixed Mode (Default)
```python
embed_spatial_video(cover, secret, key, output, adaptive=False)
extract_spatial_video(cover, stego, key, output, adaptive=False)
```

### Adaptive Mode
```python
embed_spatial_video(cover, secret, key, output, adaptive=True)
extract_spatial_video(cover, stego, key, output, adaptive=True)
```

### Or via Config
```python
# config/config.py
EmbeddingConfig.ADAPTIVE_MODE = True
# Then call without adaptive parameter
embed_spatial_video(cover, secret, key, output)
```

### Configuration Options
```python
EmbeddingConfig.COMPLEXITY_KEEP_FRACTION = 0.5  # 0.0-1.0
EmbeddingConfig.COMPLEXITY_METHOD = "gradient_variance"  # or "local_variance"
EmbeddingConfig.ADAPTIVE_SALT = b"StegaFusion-Adaptive-Selection-v1"
```

---

## Test Commands

```powershell
# Adaptive mode tests
.\.venv\Scripts\python.exe -m pytest tests/test_adaptive_mode.py -v --tb=short

# Streaming extraction regression
.\.venv\Scripts\python.exe -m pytest tests/test_spatial_video_streaming_extraction.py -v --tb=short

# All tests
.\.venv\Scripts\python.exe -m pytest -q

# Baseline vs adaptive comparison
.\.venv\Scripts\python.exe tests/test_baseline_vs_adaptive_comparison.py
```

---

## Conclusion

The implementation is **complete, tested, and safe for demonstration**. It introduces a meaningful engineering contribution (deterministic content-adaptive selection for paired-block video steganography) while maintaining full backward compatibility and exact recovery guarantees. The adaptive mode's performance overhead is justified by its design goal: embedding preferentially in textured regions where modifications are less perceptible.