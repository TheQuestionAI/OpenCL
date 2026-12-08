// ============================================================================
// Adreno 850: cache-aware FP16 row-major -> tile-K-first layout conversion
// ============================================================================
//
// Logical tensors (FP16 elements):
//   Input:  [R][K], tightly packed, K must be even.
//   Output: [T][Rp][16], where Rp = roundup(R, 64),
//           Kp = roundup(K, 16), T = Kp / 16.
//   Y[t][r][k] = X[r][16*t+k] if r < R and 16*t+k < K; otherwise 0.
//
// Both images: image1d_buffer_t, CL_R, CL_FLOAT. A pixel stores two FP16
// bit patterns. Packed bit preservation on the target is a caller assumption.
// No floating-point arithmetic is performed on the payload.
//
// Host arguments (all coordinates and strides are in 32-bit image pixels):
//   input_row = R
//   P = K / 2                       // input row stride
//   S = Rp * 8                      // output K-tile stride
//   T = Kp / 16                     // output K-tile count
//   src image width = R * P
//   dst image width = T * S
//
// Dispatch contract (2-D NDRange, zero global offset, uniform work-groups):
//   L = 64, 128, or 256
//   W = L / 64
//   local_work_size  = {L, 1}
//   global_work_size = {(Rp / 32) * L, ceil_div(T, W)}
//
//   GWS changes with LWS. Do NOT reuse the GWS of the 8x4 wave kernel.
//   Use size_t/64-bit arithmetic on the host when constructing the shapes.
//   R and K must be positive. Both images must be non-overlapping, and
//   their sizes must satisfy device limits and signed int image coordinates
//   (last pixel coordinate <= INT_MAX). Image bases must satisfy the native
//   instruction alignment requirements (at least 16 bytes in aligned mode).
//   Check device/kernel work-group limits before dispatch.
//
// Execution assumptions: wave size = 64, consecutive local IDs belong to
// the same physical wave, and native vector instructions transfer 4 adjacent
// CL_R pixels starting at the specified PIXEL coordinate.
//
//   Lane 0,1   -> row 0, first/second 128-bit chunk of the K-tile.
//   Lane 2,3   -> row 1, first/second chunk.
//   ...
//   Lane 62,63 -> row 31, first/second chunk.
//
// Every wave processes 32 rows x 1 K-tile, writing one contiguous 1024-byte
// region when its tile exists, even if some/all rows are zero padded.
// Different waves in the same work-group process the SAME 32 rows but
// adjacent K-tiles. At LWS256, a full work-group covers 128 consecutive
// input bytes per row. This enables potential cross-wave L1 spatial reuse
// if cache organization, alignment and scheduling permit it.
//
// Assumed image paths:
//   IMG_READ:  DDR -> L2 -> L1 -> registers
//   IMG_WRITE: registers -> L2 -> DDR
//
// ILP1 only. No local memory, barriers, subgroup operations or separate
// zero-fill pass. Each output pixel has exactly one owning work-item.
// ============================================================================

// ---------------------------------------------------------------------------
// Compile-time specialization
// ---------------------------------------------------------------------------
// USE_NATIVE_IMG4=0: portable scalar reference adapters (4 reads/writes).
// USE_NATIVE_IMG4=1: native 128-bit adapters (target compiler required).
// Replace img_read/img_write below or define IMG_READ4/IMG_WRITE4 in your
// target preamble if the actual intrinsic names/signatures differ.
#ifndef USE_NATIVE_IMG4
#define USE_NATIVE_IMG4 0
#endif

// K_ALIGNMENT describes the actual input K (FP16 count), NOT padded K.
// 2: arbitrary positive even K; 8: K divisible by 8; 16: divisible by 16.
#ifndef K_ALIGNMENT
#define K_ALIGNMENT 2
#endif

// ROW_ALIGNED_64=1: caller guarantees R == Rp; eliminates row guard.
#ifndef ROW_ALIGNED_64
#define ROW_ALIGNED_64 0
#endif

// TILES_EXACT=1: caller guarantees T % (LWS / 64) == 0 for this dispatch.
// To reuse this specialization across all three LWS values, require T % 4==0.
#ifndef TILES_EXACT
#define TILES_EXACT 0
#endif

// 0: native vector reads require a 16-byte aligned start address.
// 1: native vector reads also support arbitrary pixel-aligned coordinates.
#ifndef ALLOW_UNALIGNED_READ4
#define ALLOW_UNALIGNED_READ4 0
#endif

// 0: select LWS dynamically with one compiled kernel.
// 64/128/256: optionally specialize the compiler for a fixed LWS.
#ifndef FIXED_LWS
#define FIXED_LWS 0
#endif

#if K_ALIGNMENT != 2 && K_ALIGNMENT != 8 && K_ALIGNMENT != 16
#error K_ALIGNMENT must be 2, 8 or 16
#endif
#if FIXED_LWS != 0 && FIXED_LWS != 64 && FIXED_LWS != 128 && FIXED_LWS != 256
#error FIXED_LWS must be 0, 64, 128 or 256
#endif
#if (USE_NATIVE_IMG4 != 0 && USE_NATIVE_IMG4 != 1) || \
    (ROW_ALIGNED_64 != 0 && ROW_ALIGNED_64 != 1) || \
    (TILES_EXACT != 0 && TILES_EXACT != 1) || \
    (ALLOW_UNALIGNED_READ4 != 0 && ALLOW_UNALIGNED_READ4 != 1)
#error Boolean configuration macros must be 0 or 1
#endif

#if FIXED_LWS
#define WG_ATTR __attribute__((reqd_work_group_size(FIXED_LWS, 1, 1)))
#else
#define WG_ATTR
#endif

// ---------------------------------------------------------------------------
// Image instruction adapter
// ---------------------------------------------------------------------------
#if USE_NATIVE_IMG4
// These names denote the native operations described by the caller; they
// are NOT standard OpenCL built-ins. Bind them to the real compiler API.
#ifndef IMG_READ4
#define IMG_READ4(src, i) img_read((src), (int)(i))
#endif
#ifndef IMG_WRITE4
#define IMG_WRITE4(dst, i, v) img_write((dst), (int)(i), (v))
#endif
#else
// Portable semantic reference, not a guarantee of single-instruction access.
static inline float4 ref_read4(read_only image1d_buffer_t src, int i)
{
    return (float4)(read_imagef(src, i + 0).x,
                    read_imagef(src, i + 1).x,
                    read_imagef(src, i + 2).x,
                    read_imagef(src, i + 3).x);
}

static inline void ref_write4(write_only image1d_buffer_t dst, int i, float4 v)
{
    write_imagef(dst, i + 0, (float4)(v.s0, 0.0f, 0.0f, 0.0f));
    write_imagef(dst, i + 1, (float4)(v.s1, 0.0f, 0.0f, 0.0f));
    write_imagef(dst, i + 2, (float4)(v.s2, 0.0f, 0.0f, 0.0f));
    write_imagef(dst, i + 3, (float4)(v.s3, 0.0f, 0.0f, 0.0f));
}
#define IMG_READ4(src, i) ref_read4((src), (int)(i))
#define IMG_WRITE4(dst, i, v) ref_write4((dst), (int)(i), (v))
#endif

// ---------------------------------------------------------------------------
// Load one 128-bit output chunk, zero-padding the input K boundary.
// Caller guarantees row_base points to a valid input row and that the
// output tile exists. q is a row-relative pixel offset divisible by four.
// ---------------------------------------------------------------------------
static inline float4 load4_padded(read_only image1d_buffer_t src,
                                  const uint row_base,
                                  const uint q,
                                  const uint P)
{
#if K_ALIGNMENT == 16
    // All chunks of every existing output tile are fully valid and aligned.
    return IMG_READ4(src, row_base + q);
#elif K_ALIGNMENT == 8
    // The final tile can have one fully padded chunk, but no partial chunk.
    if (q < P)
        return IMG_READ4(src, row_base + q);
    return (float4)(0.0f);
#else
    // Arbitrary even K: a chunk can be full, partial or completely padded.
    float4 v = (float4)(0.0f);
    if (q >= P)
        return v;

    const uint i = row_base + q;
    const uint remaining = P - q;

#if ALLOW_UNALIGNED_READ4
    if (remaining >= 4u)
        return IMG_READ4(src, i);

    // Optional end-anchored read: use one full vector wholly within this
    // row, then select its last 1/2/3 pixels and append zeros. May reread
    // preceding pixels, but never crosses an input row or image boundary.
    if (P >= 4u)
    {
        const float4 a = IMG_READ4(src, row_base + P - 4u);
        if (remaining == 1u)
            return (float4)(a.s3, 0.0f, 0.0f, 0.0f);
        if (remaining == 2u)
            return (float4)(a.s2, a.s3, 0.0f, 0.0f);
        return (float4)(a.s1, a.s2, a.s3, 0.0f);
    }
#else
    // Alignment of the coordinate is checked in pixel units; image base
    // alignment is a separate host-side requirement.
    if (remaining >= 4u && (i & 3u) == 0u)
        return IMG_READ4(src, i);
#endif

    // Safe fallback for short rows, partial chunks or unaligned addresses.
    // Never read padding from the next input row, or past the image end.
    v.s0 = read_imagef(src, (int)i).x;
    if (remaining >= 2u) v.s1 = read_imagef(src, (int)(i + 1u)).x;
    if (remaining >= 3u) v.s2 = read_imagef(src, (int)(i + 2u)).x;
    if (remaining >= 4u) v.s3 = read_imagef(src, (int)(i + 3u)).x;
    return v;
#endif
}

// ---------------------------------------------------------------------------
// Main ILP1 kernel: 32 rows x 1 K-tile per wave.
// ---------------------------------------------------------------------------
WG_ATTR
__kernel void tilek16_vec4_32x1(
    read_only  image1d_buffer_t src,
    write_only image1d_buffer_t dst,
    const uint input_row,
    const uint P,
    const uint S,
    const uint T)
{
    // 1. Logical wave and lane within the work-group.
    const uint lid  = (uint)get_local_id(0);
    const uint lane = lid & 63u;
    const uint wave = lid >> 6;
#if FIXED_LWS
    const uint waves_per_group = FIXED_LWS / 64u;
#else
    const uint waves_per_group = (uint)get_local_size(0) >> 6;
#endif

    // 2. Work-group X selects a 32-row block. Work-group Y selects a
    // group of W adjacent K-tiles. The wave ID selects one of those tiles.
    const uint row_block = (uint)get_group_id(0);
    const uint row = (row_block << 5) + (lane >> 1);
    const uint tile = (uint)get_group_id(1) * waves_per_group + wave;

    // A whole excess wave can exit when T is not divisible by W.
    // All lanes of that wave agree on the tile guard. No barriers exist.
#if !TILES_EXACT
    if (tile >= T)
        return;
#endif

    // 3. Image coordinates. Each adjacent pair of lanes covers a row's
    // 16 FP16 elements. q is the row-relative input pixel coordinate.
    const uint chunk = (lane & 1u) << 2;
    const uint q = (tile << 3) + chunk;

    // Equivalent to tile*S + row*8 + chunk, but exposes a contiguous
    // lane-dependent offset. 32 rows = 256 pixels; each lane = 4 pixels.
    const uint dst_coord = tile * S + (row_block << 8) + (lane << 2);

    // 4. Row padding is fused: invalid rows issue no image read but still
    // write four zero pixels to the allocated output tile.
    float4 data = (float4)(0.0f);
#if !ROW_ALIGNED_64
    if (row < input_row)
#endif
    {
        data = load4_padded(src, row * P, q, P);
    }

    // 5. One 128-bit native store per lane, including padding lanes.
    // Fully existing tile: 64 lanes x 16 bytes = contiguous 1024 bytes.
    IMG_WRITE4(dst, dst_coord, data);
}

// ============================================================================
// Example host dispatch (C/C++ pseudocode, outside the OpenCL program):
//
//   size_t Rp = (size_t(R) + 63) / 64 * 64;
//   size_t Kp = (size_t(K) + 15) / 16 * 16;
//   cl_uint P = K / 2;
//   cl_uint S = Rp * 8;
//   cl_uint T = Kp / 16;
//   size_t L = 256;                 // also test 64 and 128
//   size_t W = L / 64;
//   size_t lws[2] = {L, 1};
//   size_t gws[2] = {Rp / 32 * L, (size_t(T) + W - 1) / W};
//
//   Bind arguments in this order: src, dst, R, P, S, T.
//   Pass NULL global_work_offset and explicit lws to clEnqueueNDRangeKernel.
//   Validate sizes, alignment, integer ranges and all API return values.
//
// Example build options for K divisible by 64 and arbitrary R:
//   -DUSE_NATIVE_IMG4=1 -DK_ALIGNMENT=16 -DROW_ALIGNED_64=0
//   -DTILES_EXACT=1 -DFIXED_LWS=0
//
// General even-K correctness reference:
//   -DUSE_NATIVE_IMG4=0 -DK_ALIGNMENT=2 -DROW_ALIGNED_64=0
//   -DTILES_EXACT=0 -DFIXED_LWS=0 -DALLOW_UNALIGNED_READ4=0
//
// Avoid fast floating-point math build flags for this packed-data copy.
// ============================================================================
