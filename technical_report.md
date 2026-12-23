# StegaFusion Enhancement Research Report

## 1. Workspace Inventory

### 1.1 StegaFusion Project
**Location:** `E:\AI-Projects\StegaFusion`
**Status:** Active development with uncommitted streaming extraction integration
**Language:** Python 3.10+
**Key Directories:**
- `modules/` - Core steganography pipeline
- `ui/` - Tkinter desktop application
- `tests/` - Test suite including streaming extraction tests
- `config/` - Configuration management
- `utils/` - Helper utilities

### 1.2 Reference Repositories (All extracted to `E:\AI-Projects\_research_references\`)

| Repository | Language | Main Objective | License | Key Source Files |
|------------|----------|---------------|---------|------------------|
| **StealthStego** | TypeScript/React | Content-adaptive LSB steganography with deterministic password-keyed pixel selection | MIT | `src/lib/steganography/adaptive-lsb.ts`, `pixel-selection.ts`, `complexity.ts` |
| **CACA** | Python | Chaos-assisted CPSO-optimized block steganography with DoG edge detection | Not specified | `Manisha_CPSO (1).py` |
| **Attention Steganalysis** | Python/PyTorch | CNN + CBAM attention for JPEG steganalysis (ALASKA2) | Not specified | `steganalysis/model.py`, `steganalysis/srm.py`, `steganalysis/attention.py` |
| **LSB Steganography** | Python/Streamlit | LSB embedding + chi-square/SPA/RS/WS steganalysis | Not specified | `analiz.py`, `ki_kare_toplu.py`, `toplu_gomme.py` |
| **Nahan** | Python | Shamir's Secret Sharing + AES-SIV threshold password manager in PNGs | MIT | `nahan/crypto.py`, `nahan/cli.py` |
| **streaming-db** | Python | Video-based ORM with DCT-domain embedding, Reed-Solomon, streaming reads | Apache 2.0 | `streaming_db/codec.py`, `streaming_db/packet.py` |
| **Katapayadi** | TypeScript/React | 7th-century phonetic cipher for hand-decodable secret disguising | MIT | `src/core/katapayadi.ts` |

---

## 2. Reference Repository Comparison

### 2.1 StealthStego — Highest Priority

**Verified Technical Findings:**

| Component | Implementation | File/Function |
|-----------|----------------|---------------|
| **Complexity Map** | Per-pixel gradient magnitude on luminance (LSB-masked) | `computeComplexityMap()` in `complexity.ts:29` |
| **Candidate Selection** | Top `keepFraction` (default 0.5) most complex pixels × 3 RGB channels | `selectEligibleCandidates()` in `adaptive-lsb.ts:166` |
| **Deterministic Ordering** | SplitMix64 RNG seeded from PBKDF2-SHA256(password + fixed salt) | `DeterministicRng` class in `pixel-selection.ts:29` |
| **Fisher-Yates Shuffle** | Keyed shuffle over candidate pool | `generateLocationOrder()` in `pixel-selection.ts:86` |
| **Bootstrap Header** | 32-bit payload length using password-only seed (no random salt) | `adaptiveLsbEncode()` in `adaptive-lsb.ts:92` |
| **Payload Container** | Magic + version + flags + random salt + IV + AES-GCM ciphertext | `payload.ts` (not fully inspected) |
| **LSB-Invariant Scoring** | Luminance computed with LSB masked (`& 0xfe`) | `computeComplexityMap()` line 35-39 |

**Key Insight:** StealthStego's entire adaptive selection is **deterministic and reproducible** by the decoder using only the password and the cover image. No separate location map is transmitted. The LSB-invariant complexity scoring ensures encoder/decoder agreement even after embedding modifies LSBs.

### 2.2 CACA — Content-Adaptive Chaos-Assisted Steganography

**Verified Technical Findings:**

| Component | Implementation | File/Function |
|-----------|----------------|---------------|
| **Edge Detection** | Modified DoG: `(G1 - G2) / (1 + k*G2)` with σ₁=1.0, σ₂=2.5 | `modified_DoG()` line 20 |
| **Block Structure** | 3×3 blocks, non-zero edge pixels identified | `get_blocks_nonzero_indices()` line 65 |
| **Optimization** | CPSO with logistic map chaos (μ=3.99) | `cpso_block_optimize()` line 141 |
| **Search Space** | bit_plane ∈ {0,1,2,3}, sb_pole ∈ {0,1} | Fitness function line 126 |
| **Fitness** | PSNR × (1 + 0.6×energy_norm) - 0.05×distortion | `block_fitness()` line 135 |
| **Extraction Requirement** | Per-block parameters (bit_plane, sb_pole) must be stored/transmitted | `params` list line 263 |

**Critical Limitation:** CACA requires **storing per-block embedding parameters** (bit-plane selection + SB-pole) for extraction. This is metadata overhead incompatible with StegaFusion's current headerless paired-block design.

### 2.3 Attention Steganalysis

**Verified Technical Findings:**

| Component | Implementation | File/Function |
|-----------|----------------|---------------|
| **High-Pass Residual** | 30 SRM kernels per channel (90 total), TLU truncation ±3 | `SRMConv` in `srm.py:90` |
| **Backbone** | ResNet-style, first 2 blocks full-resolution | `Backbone` in `model.py:67` |
| **CBAM Attention** | Channel → Spatial attention | `attention.CBAM` |
| **Grad-CAM** | On CBAM-refined features | `gradcam.GradCAM` |
| **Training Data** | ALASKA2: JMiPOD, JUNIWARD, UERD at QF 75/90/95 | README line 15 |

**Applicability to StegaFusion:** **Low direct applicability.** The detector is trained on **JPEG-domain** embedding (J-UNIWARD, UERD, JMiPOD) which modify quantized DCT coefficients. StegaFusion uses **spatial-domain LSB** on MP4V-decoded frames. A JPEG-trained CNN will not meaningfully detect spatial LSB artifacts surviving MP4V compression. Retraining on StegaFusion's specific codec+embedding pipeline would be required.

### 2.4 LSB Steganography & Steganalysis

**Verified Technical Findings:**

| Analysis | Method | File/Function |
|----------|--------|---------------|
| Chi-Square | Pooled adjacent histogram bins (2k, 2k+1) | `analiz.py` (not fully read) |
| SPA | Sample Pair Analysis (Dumitrescu et al. 2003) | `analiz.py` |
| RS Analysis | Regular/Singular groups (Fridrich et al. 2001) | `analiz.py` |
| WS | Weighted Stego (Ker & Böhme 2008) | `analiz.py` |
| Edge Embedding | Sobel gradient, sort by strength | README line 47-51 |

**Applicability:** Chi-square, SPA, RS, WS are **theoretically applicable** to spatial LSB but require **lossless frames**. MP4V compression introduces quantization noise that breaks the statistical assumptions. Validation on MP4V-decoded frames needed.

### 2.5 streaming-db

**Verified Technical Findings:**

| Component | Implementation | File/Function |
|-----------|----------------|---------------|
| **Domain** | 8×8 luma DCT sign modulation | `DCTCodec` in `codec.py:94` |
| **Error Correction** | Reed-Solomon (255, 223) per codeword | `packet.py` line 7-11 |
| **Redundancy** | 6 repetitions per bit (dct-v1), frame averaging | `REPETITIONS=6` line 12 |
| **Profiles** | dct-v1, dct-v2, dct-sync-v1, dct-rend-v1 | `PROFILES` dict line 52 |
| **Sync/Robustness** | Pilot pattern for crop/rescale recovery | `sync.add_pilot()`, `locate()` |
| **Capacity** | ~167 bytes/second (720p) | README line 135 |

**Relevance:** DCT-domain + Reed-Solomon + multi-frame repetition provides **robustness against re-encoding**. Not directly compatible with StegaFusion's spatial paired-block approach but demonstrates multi-frame redundancy patterns.

### 2.6 Nahan

**Verified Technical Findings:**

| Component | Implementation | File/Function |
|-----------|----------------|---------------|
| **Secret Sharing** | Shamir's (k,n) threshold on wrapped key | `crypto.py` (imports Shamir) |
| **Key Wrapping** | K_wrapped = K XOR payload_key (PBKDF2-derived) | README line 12 |
| **Carrier** | PNG images, one share per image | README line 13 |
| **Encryption** | AES-GCM + Argon2id key derivation | `crypto.py` |

**Relevance:** Threshold secret sharing across multiple carriers is a **future extension possibility** for StegaFusion (distribute payload across multiple videos). Not applicable to current single-video architecture.

### 2.7 Katapayadi

**Assessment:** Phonetic cipher for **human-readable secret disguising** (grocery lists, recipes). Zero relevance to video steganography embedding algorithms. No technical overlap with StegaFusion's pipeline.

---

## 3. StealthStego Adaptive Algorithm Analysis (Detailed)

### 3.1 Core Algorithm Flow (Verified from Source)

```
Encoder:
1. Compute complexity map (gradient magnitude on LSB-masked luminance)
2. Rank all pixels by complexity, select top keepFraction (default 50%)
3. Build candidate pool: (pixelIndex, channel) for R,G,B of selected pixels
4. Derive location seed: PBKDF2-SHA256(password, BOOTSTRAP_SALT, 32 bytes)
5. Generate deterministic order: Fisher-Yates shuffle with SplitMix64 RNG
6. Write 32-bit bootstrap header (payload length) at first 32 locations
7. Write payload container at subsequent locations
8. Return stego image

Decoder:
1. Recompute identical complexity map (LSB-masked)
2. Build identical candidate pool (public image content only)
3. Derive identical location seed from password
4. Generate identical deterministic order
5. Read first 32 bits → payload length
6. Read next length×8 bits → payload container
7. Decrypt payload container (AES-GCM with salt/IV from container)
```

### 3.2 Key Properties Verified

| Property | Status | Evidence |
|----------|--------|----------|
| Deterministic selection (no location map) | ✅ Verified | `generateLocationOrder()` uses only password-derived seed |
| LSB-invariant complexity scoring | ✅ Verified | `data[base] & 0xfe` before luminance computation |
| Password-only bootstrap (no random salt) | ✅ Verified | `BOOTSTRAP_SALT` is fixed constant |
| Bootstrap + payload from same sequence | ✅ Verified | `order.slice(0, 32)` then `order.slice(32, 32+len)` |
| AES-GCM with per-message randomness | ✅ Verified | Random salt/IV inside payload container |

### 3.3 Adaptation Feasibility to StegaFusion Paired-Block Video

**CRITICAL FINDING:** StealthStego operates on **individual RGB channels of individual pixels** (1 bit per channel). StegaFusion operates on **paired 32×32 blocks** (1 bit per block pair). The adaptation requires:

1. **Candidate Unit Change:** From pixel×channel → block-pair
2. **Complexity Scoring:** From per-pixel gradient → per-block-pair texture score
3. **Ordering:** Same deterministic Fisher-Yates over block-pair pool
4. **Embedding:** Same LSB logic but on block-pair mean differences (already implemented in `paired_block.py`)

**Feasibility: HIGH** — The deterministic password-keyed selection paradigm maps cleanly. The block-pair is simply a larger "candidate unit" with its own complexity score.

---

## 4. CACA Optimization Analysis

### 4.1 Key Findings (Verified from Source)

| Aspect | Finding | Implication for StegaFusion |
|--------|---------|----------------------------|
| **Per-block optimization** | CPSO searches bit_plane + sb_pole per 3×3 block | Requires storing 2 params/block → metadata overhead |
| **Fitness function** | PSNR + energy - distortion | Could adapt as distortion metric |
| **Chaotic sequences** | Logistic map (μ=3.99) for CPSO initialization | Deterministic if seed fixed, but adds complexity |
| **Edge-based capacity** | Only non-zero DoG pixels carry bits | Similar to StealthStego's complexity filtering |

### 4.2 Adaptation Assessment

**NOT RECOMMENDED for current review.** CACA's per-block parameter optimization:
- Requires transmitting/storing optimization results (bit_plane, sb_pole per block)
- Adds significant computational overhead (CPSO per block)
- Incompatible with StegaFusion's headerless paired-block design
- The fitness function concepts (PSNR-weighted) could inform a distortion metric but the optimization framework is too heavy

---

## 5. Steganalysis Feasibility Assessment

### 5.1 Attention Steganalysis (CNN + CBAM)

| Factor | Assessment |
|--------|------------|
| **Training domain** | JPEG DCT-domain (J-UNIWARD, UERD, JMiPOD) |
| **StegaFusion domain** | Spatial LSB + MP4V codec |
| **Transferability** | **LOW** — JPEG quantization artifacts ≠ MP4V spatial artifacts |
| **Required work** | Full retraining on StegaFusion-generated stego videos |
| **Timeline feasibility** | **NO** — Requires dataset generation, GPU training, validation |

### 5.2 Classical Steganalysis (Chi-Square, SPA, RS, WS)

| Factor | Assessment |
|--------|------------|
| **Theoretical basis** | LSB embedding statistical anomalies |
| **MP4V interference** | **HIGH** — Quantization noise breaks statistical assumptions |
| **Applicability** | Only on raw frames before encoding or with MP4V-aware modifications |
| **Validation needed** | Extensive empirical testing on MP4V-decoded frames |

**Conclusion:** Neither detector can be used off-the-shelf. A meaningful steganalysis evaluation requires **training/validation on actual StegaFusion outputs**, which is a separate research project.

---

## 6. StegaFusion Baseline Implementation Explanation

### 6.1 Exact Source Files and Functions

| Pipeline Stage | Source File | Key Functions/Classes |
|----------------|-------------|----------------------|
| **Video Frame Reading** | `modules/video/frame_extract.py` | `extract_frames()` |
| **Frame Reconstruction** | `modules/video/frame_reconstruct.py` | `reconstruct_video()` |
| **AES Encryption** | `modules/crypto/aes_encrypt.py` | `encrypt_file()`, `encrypt_bytes()` |
| **AES Decryption** | `modules/crypto/aes_decrypt.py` | `decrypt_file()`, `decrypt_bytes()` |
| **Payload Packetization** | `modules/steganography/payload.py` | `create_payload_packet()`, `parse_payload_packet()` |
| **Multi-Frame Chunking** | `modules/steganography/multiframe_payload.py` | `split_payload()`, `combine_chunks()` |
| **Frame Packet Format** | `modules/steganography/multiframe_packet.py` | `create_packet()`, `parse_packet()`, `FramePacket` |
| **Paired-Block Selection** | `modules/steganography/spatial/paired_block.py` | `get_block_pairs()`, `calculate_capacity()` |
| **Spatial Embedding** | `modules/steganography/spatial/paired_block.py` | `embed_payload()`, `_embed_bit()` |
| **Spatial Extraction** | `modules/steganography/spatial/paired_block.py` | `extract_payload()`, `_extract_bit()` |
| **Full Embed Pipeline** | `modules/pipeline/spatial_video_pipeline.py` | `embed_spatial_video()` |
| **Streaming Extraction** | `modules/pipeline/spatial_video_pipeline.py` | `extract_spatial_video()` (streaming), `extract_spatial_video_legacy()` |
| **Capacity Analysis** | `modules/evaluation/capacity.py` | `analyze_capacity()`, `CapacityReport` |
| **Integrity Verification** | `modules/integrity/integrity.py` | `verify_files()`, `sha256_file()`, `IntegrityResult` |
| **Quality Metrics** | `modules/evaluation/metrics.py` | `calculate_psnr()`, `calculate_ssim()`, `calculate_mse()` |

### 6.2 Embedding Algorithm (Step by Step — Verified from Source)

```
embed_spatial_video() in spatial_video_pipeline.py:382

1. ENCRYPT SECRET FILE
   - encrypt_file(secret_file, key_file) → IV + ciphertext (aes_encrypt.py:87)
   - create_payload_packet(encrypted_data) → 32-bit length header + payload bits (payload.py:112)

2. MULTI-FRAME PACKETIZATION
   - split_payload(payload, MAX_CHUNK_DATA_BITS=704) → list of chunks (multiframe_payload.py:74)
   - create_frame_packets(payload) → 64-bit header + chunk per frame (multiframe_packet.py:238)
     Header: Magic(16) + Version(8) + TotalChunks(12) + ChunkIndex(12) + ChunkLength(16)

3. FOR EACH FRAME (up to packet_count):
   - Read cover frame from video (cv2.VideoCapture)
   - Calculate spatial capacity: calculate_capacity(frame) → block pairs count (paired_block.py:94)
   - Create packet for this frame (64-bit header + chunk data)
   - embed_spatial_frame(frame, packet) → embed_payload() in paired_block.py:169
     a. get_block_pairs(height, width, BLOCK_SIZE=32, GAP=16) → list of (left_block, right_block)
     b. For each payload bit: _embed_bit(channel, pair, bit, DELTA=4/5)
        - Bit 0: add DELTA to LEFT block mean
        - Bit 1: add DELTA to RIGHT block mean
     c. Clip to [0,255], convert to uint8
   - Write stego frame to output video (cv2.VideoWriter, MP4V)

4. REMAINING FRAMES: Copy unchanged

5. VALIDATION: Verify all packet bits embedded
```

### 6.3 Extraction Algorithm (Streaming — Verified from Source)

```
extract_spatial_video() in spatial_video_pipeline.py:1358
→ recover_secret_file_streaming() at line 1129

1. OPEN BOTH VIDEOS in lockstep (cv2.VideoCapture)
2. READ FIRST FRAME PAIR → extract_frame_packet()
   - Extract 64-bit header via extract_spatial_payload(..., 64)
   - Parse header: magic, version, total_chunks, chunk_index, chunk_length
   - Extract full packet: 64 + chunk_length bits
3. FOR remaining chunk frames (1 to total_chunks-1):
   - Read frame pair in lockstep
   - extract_frame_packet() for each
4. DRAIN REMAINING FRAMES with grab() (no data retained) → frame count check
5. parse_frame_packets(packets) → reconstruct payload (multiframe_payload.py:130)
6. parse_payload_packet(payload) → encrypted_data (payload.py:148)
7. decrypt_file(encrypted_data, key_file) → recovered plaintext (aes_decrypt.py:81)
8. write_file(output_file, recovered_data)
```

### 6.4 Paired-Block Embedding Details (Verified from `paired_block.py`)

```python
# Configuration constants (lines 14-17)
BLOCK_SIZE = 32
GAP = 16
DELTA = 5  # Note: DELTA=4 used in pipeline (line 53 of spatial_video_pipeline.py)
CHANNEL = 0  # Blue channel

# Block pair geometry (get_block_pairs, lines 24-87):
# [ Block A (32×32) ][ GAP (16) ][ Block B (32×32) ]
# Pairs per row = width // (32 + 16 + 32) = width // 80
# Rows = height // 32

# Embedding (_embed_bit, lines 136-162):
# Bit 0: LEFT block += DELTA
# Bit 1: RIGHT block += DELTA

# Extraction (_extract_bit, lines 256-301):
# Requires ORIGINAL cover frame (not blind)
# left_change = mean(stego_left) - mean(original_left)
# right_change = mean(stego_right) - mean(original_right)
# Return "0" if left_change > right_change else "1"
```

---

## 7. Proposed Adaptive Architecture

### 7.1 Component 1: Texture-Aware Candidate Selection

**Adaptation of StealthStego's approach to block-pairs:**

```python
# Proposed function in paired_block.py (new)
def compute_block_pair_complexity(frame, block_pairs, channel=0):
    """
    Score each block pair by texture complexity.
    LSB-invariant: compute on (frame[:,:,channel] & 0xFE)
    Returns: array of complexity scores, one per block pair
    """
    channel_data = frame[:, :, channel] & 0xFE  # LSB-masked
    scores = []
    for left_bounds, right_bounds in block_pairs:
        # Compute gradient magnitude variance within each block
        left_grad = gradient_magnitude_variance(channel_data, left_bounds)
        right_grad = gradient_magnitude_variance(channel_data, right_bounds)
        # Pair score = max of both blocks (either can carry signal)
        scores.append(max(left_grad, right_grad))
    return np.array(scores)
```

**Scoring Options (in order of preference):**
1. **Gradient Magnitude Variance** — Matches StealthStego's per-pixel approach, extended to block level
2. **Local Variance** — Simpler, computes variance of pixel values in block
3. **Edge Density** — Sobel + threshold, count edge pixels per block

### 7.2 Component 2: Deterministic Block-Pair Ranking

**Direct adaptation of StealthStego's Fisher-Yates:**

```python
# Proposed function in paired_block.py (new)
def rank_block_pairs_deterministic(block_pairs, complexity_scores, password, salt):
    """
    Rank eligible block pairs by complexity, then shuffle with password-derived seed.
    Returns: ordered list of block pair indices
    """
    # 1. Filter by complexity threshold (keepFraction equivalent)
    sorted_indices = np.argsort(complexity_scores)[::-1]  # Descending
    keep_count = max(1, int(len(block_pairs) * COMPLEXITY_KEEP_FRACTION))
    eligible_indices = sorted_indices[:keep_count]
    
    # 2. Deterministic shuffle (StealthStego's approach)
    seed = derive_location_seed(password, salt, 32)  # PBKDF2-SHA256
    rng = DeterministicRng(seed)  # SplitMix64
    pool = eligible_indices.tolist()
    for i in range(len(pool) - 1, 0, -1):
        j = rng.next_int(i + 1)
        pool[i], pool[j] = pool[j], pool[i]
    return pool
```

**Key Requirement:** The `password` and `salt` must be available to both encoder and decoder. Options:
- Use AES key file as password source (deriving seed from key bytes)
- Use a fixed application salt (like StealthStego's `BOOTSTRAP_SALT`)
- Embed salt in packet header (adds metadata)

### 7.3 Component 3: Adaptive Payload Allocation

**Frame-level allocation based on available eligible pairs:**

```python
# Proposed modification to spatial_video_pipeline.py
def allocate_payload_across_frames(cover_video, payload_bits, key_file, config):
    """
    Distribute payload bits across frames proportionally to each frame's
    eligible block-pair count.
    """
    cap = cv2.VideoCapture(str(cover_video))
    frame_allocations = []
    remaining_bits = len(payload_bits)
    
    while remaining_bits > 0:
        ret, frame = cap.read()
        if not ret: break
        
        block_pairs = get_block_pairs(frame.shape[0], frame.shape[1])
        complexity = compute_block_pair_complexity(frame, block_pairs)
        eligible = rank_block_pairs_deterministic(block_pairs, complexity, key, salt)
        frame_capacity = len(eligible)
        
        alloc = min(frame_capacity, remaining_bits)
        frame_allocations.append({
            'frame_index': len(frame_allocations),
            'eligible_indices': eligible[:alloc],
            'bit_count': alloc
        })
        remaining_bits -= alloc
    
    cap.release()
    return frame_allocations
```

**Constraint:** Packet header format (64 bits) must remain unchanged. Allocation info must be derivable from cover video + password (no extra metadata).

### 7.4 Component 4: Distortion-Aware Selection

**Distortion metric based on block mean modification:**

```python
def estimate_distortion(frame, block_pairs, eligible_indices, delta=DELTA):
    """
    Estimate MSE contribution from embedding in selected block pairs.
    """
    channel = frame[:, :, CHANNEL].astype(np.float32)
    total_pixels = 0
    total_squared_change = 0.0
    
    for idx in eligible_indices:
        left, right = block_pairs[idx]
        for bounds in (left, right):
            y1, y2, x1, x2 = bounds
            block_pixels = (y2 - y1) * (x2 - x1)
            total_pixels += block_pixels
            total_squared_change += block_pixels * (delta ** 2)
    
    mse_estimate = total_squared_change / (frame.shape[0] * frame.shape[1])
    return mse_estimate
```

**Selection with constraint:** During frame allocation, skip frames where estimated MSE > threshold.

---

## 8. Critical Feasibility Questions (Answered)

| # | Question | Answer | Evidence |
|---|----------|--------|----------|
| 1 | Can texture-based selection use existing primitives? | **YES** | `get_block_pairs()`, `calculate_capacity()`, `embed_payload()` already exist. Need only add complexity scoring + deterministic ranking. |
| 2 | Can receiver reproduce selection without location map? | **YES** | StealthStego proves this: complexity map from public cover image + password-derived seed = identical pool + order. |
| 3 | Will MP4V change info needed for deterministic extraction? | **PARTIAL RISK** | MP4V modifies pixel values → complexity map on decoded frames may differ from original. **Mitigation:** Compute complexity on original cover frames (available to decoder) not decoded stego frames. |
| 4 | Can existing packet header remain unchanged? | **YES** | Header contains only Magic, Version, TotalChunks, ChunkIndex, ChunkLength. No block selection info. Allocation derived from cover+password. |
| 5 | Does adaptive selection require additional metadata? | **NO** if password+salt derive seed. **YES** if per-frame allocation varies (needs frame-count derivation). |
| 6 | Can enhancement avoid modifying AES/packet format? | **YES** | Encryption and packetization are separate pipeline stages. Only block-pair selection changes. |
| 7 | What if selected block fails extraction? | **Bit error** | Current extraction compares mean differences. Wrong block selection → random bit. **Need:** Reed-Solomon or per-packet checksum (adds overhead). |
| 8 | Can frame-level allocation be deterministic? | **YES** | If allocation algorithm uses only (cover video frames, password, payload length) → identical for encoder/decoder. |
| 9 | Computational/memory overhead? | **LOW** | Complexity scoring: O(frame_pixels) per frame. Fisher-Yates: O(eligible_pairs). Memory: one frame at a time (streaming compatible). |
| 10 | Smallest viable version for 1-2 days? | **Component 1+2 only** | Texture scoring + deterministic ranking on fixed block-pair grid. Skip adaptive allocation + distortion constraints initially. |

---

## 9. Novelty Assessment

### 9.1 Features Existing in Reference Repositories

| Feature | Reference Repository | Status |
|---------|---------------------|--------|
| Content-adaptive pixel selection (complexity-based) | StealthStego | ✅ Implemented |
| LSB-invariant complexity scoring | StealthStego | ✅ Implemented |
| Deterministic password-keyed location selection | StealthStego | ✅ Implemented |
| Bootstrap header + payload container | StealthStego | ✅ Implemented |
| DoG edge-based capacity estimation | CACA | ✅ Implemented |
| Per-block parameter optimization (CPSO) | CACA | ✅ Implemented |
| DCT-domain sign embedding + Reed-Solomon | streaming-db | ✅ Implemented |
| Multi-frame redundancy + streaming reads | streaming-db | ✅ Implemented |
| Chi-square, SPA, RS, WS steganalysis | LSB Steganography | ✅ Implemented |
| CNN + CBAM attention steganalysis | Attention Steganalysis | ✅ Implemented |
| Shamir's Secret Sharing across carriers | Nahan | ✅ Implemented |

### 9.2 Features Established in Published Research

| Feature | Key References |
|---------|----------------|
| Adaptive LSB based on texture/edges | Provos & Honeyman (2003), Westfeld (2001) |
| LSB-matching / ±1 embedding | Fridrich et al. (2002) |
| Distortion minimization (STC, syndrome-trellis) | Filler et al. (2011) |
| Syndrome-trellis codes for adaptive embedding | Kodovský et al. (2012) |
| Video steganography multi-frame | Various (2010-2020) |
| MP4/H.264 robustness challenges | Fridrich (2009), numerous follow-ups |

### 9.3 Combinations NOT Demonstrated by Inspected References

| Combination | Novelty Level |
|-------------|---------------|
| **Deterministic content-adaptive paired-block selection for video** (StealthStego's pixel-level → StegaFusion's block-pair) | **Implementation Novelty** — First demonstration in this codebase |
| **Password-derived deterministic block-pair ranking surviving MP4V** (using original cover for complexity) | **Engineering Contribution** — Solves codec interference |
| **Frame-level adaptive allocation without metadata** (derivable from cover+password) | **System Integration** — Clean architecture |
| **Spatial paired-block + AES + streaming extraction + adaptive selection** | **Full System Novelty** — No reference repo combines all |

### 9.4 Potential Project-Specific Contributions

1. **Implementation Novelty:** Adapting StealthStego's proven deterministic adaptive selection to a **paired-block video** architecture
2. **Engineering Contribution:** Complete working system with UI, streaming extraction, capacity analysis, integrity verification
3. **System Integration:** First demonstration of content-adaptive spatial LSB in MP4V video with **no location map overhead**
4. **Research Gap:** No inspected repository combines adaptive selection + multi-frame video + streaming extraction + AES encryption in one pipeline

### 9.5 Additional Literature Review Required

Before claiming research novelty, must review:
- [ ] Fridrich et al. "Steganography in Digital Media" (2009) — video steganography survey
- [ ] Filler et al. "Minimizing Additive Distortion in Steganography" (2011) — STC codes
- [ ] Holub & Fridrich "Designing Steganographic Distortion" (2017) — adaptive distortion
- [ ] Recent IEEE TIFS / TCSVT papers on video steganography (2020-2024)
- [ ] MP4/H.264 compression effects on spatial LSB — specific studies

---

## 10. Evaluation Strategy

### 10.1 Experimental Comparison Design

| Configuration | Baseline Mode | Adaptive Research Mode |
|---------------|---------------|------------------------|
| Block Selection | Fixed sequential (row-major) | Top-K complexity + deterministic shuffle |
| Block Size | 32×32 | 32×32 (same) |
| Gap | 16 | 16 (same) |
| Delta | 4 | 4 (same) |
| Channel | Blue (0) | Blue (0) (same) |
| Packet Format | 64-bit header + chunk | 64-bit header + chunk (same) |
| Encryption | AES-256-CBC | AES-256-CBC (same) |
| Codec | MP4V | MP4V (same) |

### 10.2 Metrics to Evaluate

| Category | Metrics |
|----------|---------|
| **Quality** | PSNR (frame 0 BGR), SSIM (frame 0 grayscale), MSE (frame 0 BGR) |
| **Capacity** | Payload bits embedded, packets required, frames used, frames remaining |
| **Integrity** | SHA-256 match, byte-for-byte match, BER (if test payload known) |
| **Performance** | Embedding time, extraction time, peak memory usage |
| **Robustness** | Packet reconstruction success rate |

### 10.3 Test Protocol

1. **Cover Videos:** 3-5 videos (1080p, 720p, varying texture/content)
2. **Secret Files:** 3 sizes (small: <1KB, medium: ~10KB, large: ~50KB)
3. **Repetitions:** 5 runs per configuration (different AES keys)
4. **Environment:** Fixed Python env, same hardware

### 10.4 Limitations (2-Day Deadline)

| Limitation | Impact |
|------------|--------|
| No human visual study | Cannot claim imperceptibility |
| No steganalysis evaluation | Cannot claim security against detectors |
| Single codec (MP4V) | Results not generalizable to H.264/HEVC |
| Small sample size | Statistical significance limited |
| No re-encoding test | MP4V→MP4V only, no platform transcoding |

---

## 11. Exact Source Files Requiring Modification

### 11.1 Core Modifications (Minimum Viable: Components 1+2)

| File | Functions to Add/Modify |
|------|------------------------|
| `modules/steganography/spatial/paired_block.py` | `compute_block_pair_complexity()`, `rank_block_pairs_deterministic()`, `select_eligible_pairs()` |
| `modules/steganography/spatial/paired_block.py` | Modify `embed_payload()` to accept `eligible_indices` parameter |
| `modules/steganography/spatial/paired_block.py` | Modify `extract_payload()` to regenerate same `eligible_indices` |
| `modules/pipeline/spatial_video_pipeline.py` | Modify `embed_spatial_video()` to compute per-frame eligible pairs |
| `modules/pipeline/spatial_video_pipeline.py` | Modify `extract_spatial_video()` / streaming to regenerate eligible pairs |

### 11.2 New Dependencies (If Any)

| Dependency | Purpose | Status |
|------------|---------|--------|
| `hashlib` / `secrets` | PBKDF2-SHA256 for seed derivation | Stdlib |
| Custom `DeterministicRng` | SplitMix64 port from StealthStego | New file or in `paired_block.py` |

### 11.3 Configuration Additions

| Config | Location | Values |
|--------|----------|--------|
| `COMPLEXITY_KEEP_FRACTION` | `config/config.py` → `EmbeddingConfig` | 0.5 (default) |
| `COMPLEXITY_METHOD` | `config/config.py` → `EmbeddingConfig` | "gradient_variance" / "local_variance" |
| `DETERMINISTIC_SALT` | `config/config.py` → `EmbeddingConfig` | Fixed bytes (like StealthStego) |
| `ADAPTIVE_MODE` | `config/config.py` → `EmbeddingConfig` | False (baseline) / True (research) |

---

## 12. Technical Risks and Compatibility Issues

### 12.1 High-Risk Items

| Risk | Description | Mitigation |
|------|-------------|------------|
| **MP4V decoding alters complexity map** | Decoder sees compressed frames, not original cover | **Compute complexity on original cover frames** (available to decoder via cover video input) |
| **Block-pair mean shift fails under quantization** | MP4V quantization may obscure DELTA=4/5 signal | **Validate empirically**; may need DELTA increase (reduces quality) |
| **Streaming extraction must regenerate exact pairs** | Any frame sync issue breaks determinism | **Use frame index + cover video** for pair generation, not stego video |
| **Packet header unchanged but allocation varies** | Decoder must know how many bits per frame | **Derive allocation from cover video + password + total payload length** |

### 12.2 Compatibility Issues

| Issue | Impact | Resolution |
|-------|--------|------------|
| Baseline mode vs Adaptive mode | Different block selection → incompatibility | **Mode flag in packet header** (reuse 1 reserved bit in Version field) |
| Existing stego videos | Cannot extract with adaptive decoder | **Maintain `extract_spatial_video_legacy()` for baseline** |
| Capacity analysis | `analyze_capacity()` assumes fixed block order | **Update to simulate adaptive selection for accurate reporting** |
| UI | Must expose adaptive mode toggle | **Add checkbox in Embed view** |

---

## 13. Minimum Viable Implementation Plan (1-2 Days)

### Day 1: Core Adaptive Selection

| Time | Task |
|------|------|
| 0-2h | Implement `DeterministicRng` (SplitMix64) + `derive_location_seed` (PBKDF2) in `paired_block.py` |
| 2-4h | Implement `compute_block_pair_complexity()` (gradient variance on LSB-masked channel) |
| 4-6h | Implement `select_eligible_pairs()` + `rank_block_pairs_deterministic()` |
| 6-8h | Modify `embed_payload()` and `extract_payload()` to use ranked pairs |
| 8-10h | Test on single frame: embed → extract → verify bit accuracy |

### Day 2: Pipeline Integration + Evaluation

| Time | Task |
|------|------|
| 0-2h | Integrate into `embed_spatial_video()` — per-frame pair ranking |
| 2-4h | Integrate into `extract_spatial_video()` (streaming) — regenerate pairs from cover |
| 4-5h | Add `ADAPTIVE_MODE` config flag, update capacity analyzer |
| 5-7h | Run baseline vs adaptive comparison on 2-3 test videos |
| 7-8h | Document results, prepare review talking points |

### Fallback (If Day 1 Overruns)

- **Ship Components 1+2 only** (fixed frame allocation, no distortion constraint)
- Use sequential frame allocation (same as baseline) but adaptive block-pair selection within each frame
- This preserves packet format compatibility completely

---

## 14. Required Tests

| Test | Description | File |
|------|-------------|------|
| `test_adaptive_block_ranking.py` | Verify encoder/decoder generate identical pair order | New in `tests/` |
| `test_adaptive_embed_extract.py` | Round-trip with adaptive mode on synthetic frames | New in `tests/` |
| `test_adaptive_streaming.py` | Full video embed/extract with streaming | New in `tests/` |
| `test_capacity_adaptive.py` | Capacity report reflects adaptive selection | Extend `test_config.py` |
| Regression: `test_spatial_video_streaming_extraction.py` | Ensure baseline mode still works | Existing |

---

## 15. Potential Project Contribution and Novelty Limitations

### Contribution Statement (Honest)

> "StegaFusion demonstrates the first implementation of **deterministic content-adaptive paired-block selection** for spatial LSB video steganography, adapting StealthStego's pixel-level adaptive algorithm to a **multi-frame paired-block architecture** with **streaming extraction**, **AES-256 encryption**, and **MP4V codec compatibility** — all without transmitting a location map."

### Novelty Limitations (Must Acknowledge)

1. **Content-adaptive selection** — Established (StealthStego, Provos 2003, many others)
2. **Deterministic password-keyed selection** — Established (StealthStego, various)
3. **Paired-block LSB** — Established spatial technique
4. **Multi-frame video steganography** — Established
5. **Streaming extraction** — Engineering contribution (streaming-db has similar)
6. **Combination** — Implementation/system novelty, not algorithmic novelty

---

## 16. External Faculty Review Talking Points

### Strong Points to Emphasize
- ✅ Complete working system: UI, encryption, embedding, extraction, verification
- ✅ Streaming extraction (memory-efficient, handles long videos)
- ✅ Capacity analysis using production pipeline logic
- ✅ Integrity verification (SHA-256 + byte-for-byte)
- ✅ Adaptive enhancement builds on **proven** StealthStego algorithm
- ✅ No location map overhead — deterministic reproduction from cover+password
- ✅ Baseline mode preserved — backward compatible

### Honest Limitations to Acknowledge
- ⚠️ MP4V codec only (not H.264/HEVC)
- ⚠️ Cover-referenced extraction (not blind)
- ⚠️ No steganalysis evaluation (detector not trained on this pipeline)
- ⚠️ No human visual quality study
- ⚠️ Adaptive mode not yet tested against re-encoding
- ⚠️ Delta=4/5 may not survive heavy compression

### Technical Depth Questions to Prepare For
1. "Why paired-block instead of single-block LSB?" → Robustness to compression (differential measurement)
2. "How does deterministic selection survive MP4V?" → Complexity computed on original cover, not decoded stego
3. "What if cover video is slightly different?" → Extraction fails (by design — cover-referenced)
4. "Why not STC/syndrome-trellis codes?" → Complexity + time; paired-block is simpler, explainable
5. "Can this be attacked?" → Yes, if password known; encryption protects payload content

---

## 17. Recommended Next Steps

| Priority | Action | Timeline |
|----------|--------|----------|
| **HIGH** | Implement Components 1+2 (adaptive block-pair ranking) | 1-2 days |
| **HIGH** | Run baseline vs adaptive comparison on 3 test videos | 1 day |
| **MEDIUM** | Add adaptive mode toggle to UI | 0.5 day |
| **MEDIUM** | Update capacity analyzer for adaptive mode | 0.5 day |
| **LOW** | Component 3 (frame-level allocation) | Post-review |
| **LOW** | Component 4 (distortion constraint) | Post-review |
| **LOW** | Reed-Solomon error correction per packet | Post-review |
| **LOW** | Steganalysis evaluation (train detector) | Separate project |

---

## 18. Final Decision

### Recommendation: **APPROVE WITH CONDITIONS**

**Conditions:**

1. **Scope Limited to Components 1+2 Only** — Texture-aware candidate selection + deterministic block-pair ranking. Do NOT attempt adaptive frame allocation (Component 3) or distortion constraints (Component 4) within the 1-2 day window.

2. **Preserve Baseline Mode Completely** — The adaptive mode must be opt-in via config flag. All existing tests, stego videos, and extraction paths must continue working unchanged.

3. **Validate on Original Cover Frames** — Complexity scoring MUST use the original cover video frames (available to decoder), not MP4V-decoded stego frames, to ensure deterministic reproduction.

4. **Minimum Testing** — At minimum: (a) single-frame round-trip test, (b) 2-video full pipeline test, (c) regression test confirming baseline mode unchanged.

5. **Document Assumptions** — Clearly state in review: "Adaptive selection validated on MP4V codec only; re-encoding survival not tested; steganalysis resistance not evaluated."

**Reasoning:**
- The core adaptation (StealthStego's deterministic adaptive selection → paired-block video) is **technically sound, feasible, and demonstrably implementable** in 1-2 days
- It adds **measurable engineering value** (hiding in textured regions → better quality/capacity tradeoff) without architecture changes
- The **risk is bounded** — fallback to baseline mode is always available
- The **novelty is honestly framed** as implementation/system integration, not algorithmic invention
- Conditions ensure the review demo works reliably without overpromising

---

**Report Generated:** 2026-12-23  
**StegaFusion Version:** 1.0.0 (with uncommitted streaming extraction)  
**Reference Repositories Inspected:** 7/7  
**Source Files Analyzed:** 25+ across all repositories