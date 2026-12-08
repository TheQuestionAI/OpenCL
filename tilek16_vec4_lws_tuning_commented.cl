/*
 * ============================================================================
 * Adreno 850 - FP16 Row-Major to Tile-K-First Layout Conversion
 * ============================================================================
 *
 * 1. Tensor layout and host-side contract
 * ---------------------------------------
 * Input  FP16 shape : [R][K]              (dense row-major)
 * Output FP16 shape : [T][Rp][16]         (tile-K-first)
 *
 * R  = input_row; R > 0
 * K  = input_k;   K > 0 and K % 2 == 0
 * Rp = roundup(R, 64)
 * Kp = roundup(K, 16)
 * T  = Kp / 16
 *
 * Both images are image1d_buffer_t with format {CL_R, CL_FLOAT}.
 * Each 32-bit image pixel holds two packed FP16 elements. Under the
 * caller's stated assumption, image transfers preserve these packed bits.
 * No numerical FP16-to-FP32 conversion is performed by this kernel.
 *
 * All image coordinates and strides below are measured in 32-bit pixels,
 * NOT bytes, FP16 elements, or 128-bit vector indices.
 *
 * P = K / 2  : input row stride, in pixels
 * S = Rp * 8 : output K-tile stride, in pixels
 *
 * Input image width  = R * P pixels.
 * Output image width = T * S pixels.
 * Input and output storage must not overlap.
 *
 * For tile t, row r, and pixel p within that tile (0 <= p < 8):
 *
 *     src_index = r * P + t * 8 + p
 *     dst_index = t * S + r * 8 + p
 *
 * The output pixel is copied from the input if r < R and t*8+p < P;
 * otherwise both packed FP16 elements are set to positive zero.
 * Every allocated output pixel is written exactly once. No output
 * pre-initialization or separate padding kernel is needed.
 *
 * 2. Native vector image instructions
 * ------------------------------------
 * The native adapter must implement the following semantics:
 *
 *     img_read(src, i)       -> float4 containing pixels i ... i+3
 *     img_write(dst, i, v)   -> write v.s0 ... v.s3 to pixels i ... i+3
 *
 * Each native operation transfers 4 consecutive FP32 pixels (128 bits),
 * corresponding to 8 FP16 elements. These are vendor-specific operations,
 * not standard OpenCL image built-ins. The reference implementation below
 * uses four scalar image operations and is intended for functional testing.
 *
 * The destination image base must satisfy the native write alignment
 * requirement (16 bytes if required by the instruction). If aligned reads
 * are required, the source image base must also be 16-byte aligned.
 *
 * 3. Wave64 mapping (output-major)
 * ---------------------------------
 * One logical Wave64 processes 8 rows x 4 K-tiles per vector instruction.
 * Each tile-row contains 8 pixels, or 2 vector blocks of 4 pixels each.
 * Thus 8 rows * 4 tiles * 2 vector blocks = 64 work-items.
 *
 * Lane ID bit layout:
 *
 *     bits [5:4] : tile within the wave (0..3)
 *     bits [3:1] : row within the wave  (0..7)
 *     bit  [0]   : vector within tile-row (0..1)
 *
 * Example lane ordering (each pair denotes one 16-FP16 tile-row):
 *
 *                Tile 0    Tile 1    Tile 2    Tile 3
 *     Row 0        0,1      16,17     32,33     48,49
 *     Row 1        2,3      18,19     34,35     50,51
 *     ...          ...       ...       ...       ...
 *     Row 7      14,15      30,31     46,47     62,63
 *
 * For a fully valid wave and one vector instruction:
 *     Input  : 8 contiguous regions of 128 bytes (one per row).
 *     Output : 4 contiguous regions of 256 bytes (one per K-tile).
 *     Total  : 1024 bytes loaded and 1024 bytes stored.
 * These are logical address regions, not guaranteed hardware transactions.
 *
 * No local memory, barriers, subgroup shuffles, or FP arithmetic are used.
 * The mapping assumes the actual subgroup size is 64 and that consecutive
 * local linear IDs form a wave. The kernel does not force a subgroup size.
 *
 * 4. Work-group size and dispatch
 * --------------------------------
 *   LWS = (64,1), (128,1), or (256,1)
 *   GWS = (Rp * 8, ceil(T / (4 * ILP)))
 *   Global work offset = NULL (zero)
 *
 * With ILP=1:
 *     LWS 64  -> 1 wave  ->  8 rows x 4 tiles / work-group
 *     LWS 128 -> 2 waves -> 16 rows x 4 tiles / work-group
 *     LWS 256 -> 4 waves -> 32 rows x 4 tiles / work-group
 *
 * With ILP=2, the K-tile dimension doubles to 8 for every work-group.
 * The per-instruction wave mapping is unchanged by either LWS or ILP.
 * Rp is a multiple of 64, so GWS.x is a multiple of 512 and is divisible
 * by all three supported local sizes without additional row guards.
 *
 * The host must check CL_DEVICE_IMAGE_MAX_BUFFER_SIZE, per-dimension and
 * kernel-specific work-group limits, and all size/coordinate calculations.
 * In particular, actual image pixel indices must fit signed int coordinates;
 * compute allocation sizes and roundup on the host using wide integers.
 *
 * 5. Typical build options (cache specialized programs on the host)
 * ----------------------------------------------------------------
 * Example: R=130, K=4096, ILP2, runtime LWS selection:
 *
 *   -DILP=2 -DK_ALIGNMENT=16 -DROW_ALIGNED=0 -DTILES_EXACT=1
 *   -DALLOW_UNALIGNED_READ4=0 -DUSE_NATIVE_IMG4=1 -DFIXED_LWS=0
 *
 * Rp=192, P=2048, S=1536, T=256, GWS=(1536,32).
 * Select LWS=(64,1), (128,1), or (256,1) at enqueue time.
 * USE_NATIVE_IMG4=1 requires the actual vendor intrinsic definitions.
 * ============================================================================
 */

// ============================================================================
// Compile-time tuning and shape specialization
// ============================================================================

// Number of independent 128-bit vector blocks handled by each work-item.
// ILP1: one 8-row x 4-tile region per wave.
// ILP2: two independent regions, separated by four K-tiles.
// ILP2 reduces wave count for aligned shapes and may improve latency hiding,
// at the expense of additional live registers and possibly lower occupancy.
#ifndef ILP
#define ILP 1
#endif

// K_ALIGNMENT describes the guaranteed alignment of logical FP16 K, not P.
// 16: every vector in every allocated K-tile is valid for a valid row.
//  8: each vector is either entirely valid or entirely padding.
//  2: general even-K case; partial vectors of 1..3 pixels are possible.
// Host: choose 16 if K%16==0, else 8 if K%8==0, else 2.
#ifndef K_ALIGNMENT
#define K_ALIGNMENT 2
#endif

// Set to 1 only if R == Rp (R % 64 == 0). This removes the row validity
// check, because every dispatched row then corresponds to real input data.
#ifndef ROW_ALIGNED
#define ROW_ALIGNED 0
#endif

// Set to 1 only if T % (4 * ILP) == 0. This removes guards for the last
// K-tile group. A nonexistent tile must never be written to the output.
#ifndef TILES_EXACT
#define TILES_EXACT 0
#endif

// Set to 1 only when the native read supports arbitrary pixel coordinates
// (4-byte aligned addresses, including non-16-byte-aligned starts).
// Otherwise, vector reads are restricted to aligned starts and a scalar
// fallback handles unaligned input rows and partial vectors.
#ifndef ALLOW_UNALIGNED_READ4
#define ALLOW_UNALIGNED_READ4 0
#endif

// 0: standard OpenCL reference path for functional validation.
// 1: native 128-bit image operations for performance measurements.
#ifndef USE_NATIVE_IMG4
#define USE_NATIVE_IMG4 0
#endif

// 0: one compiled kernel may be dispatched with any supported LWS.
// 64/128/256: compile-time work-group specialization for a second tuning pass.
// A nonzero value must match the actual LWS used by the host.
#ifndef FIXED_LWS
#define FIXED_LWS 0
#endif

// Reject unsupported compile-time configuration values.
#if ILP != 1 && ILP != 2
#error ILP must be 1 or 2
#endif
#if K_ALIGNMENT != 2 && K_ALIGNMENT != 8 && K_ALIGNMENT != 16
#error K_ALIGNMENT must be 2, 8 or 16
#endif
#if FIXED_LWS != 0 && FIXED_LWS != 64 && FIXED_LWS != 128 && FIXED_LWS != 256
#error FIXED_LWS must be 0, 64, 128 or 256
#endif

// Do not impose reqd_work_group_size in runtime tuning mode. The attribute
// fixes the work-group dimensions, not the hardware subgroup (wave) size.
#if FIXED_LWS
#define WG_ATTR __attribute__((reqd_work_group_size(FIXED_LWS, 1, 1)))
#else
#define WG_ATTR
#endif

// ============================================================================
// 128-bit image read/write adapter
// ============================================================================

#if USE_NATIVE_IMG4

// Replace or bind these two adapter names to the actual Qualcomm compiler
// intrinsics. Both coordinates are pixel indices, not vector indices.
#define IMG_READ4(src, i) img_read(src, (int)(i))
#define IMG_WRITE4(dst, i, v) img_write(dst, (int)(i), v)

#else

// Standard OpenCL read_imagef on CL_R returns a float4, but only its .x
// component contains the stored pixel payload. Read four consecutive pixel
// coordinates explicitly to reproduce the native 128-bit read semantics.
inline float4 ref_read4(read_only image1d_buffer_t src, int i)
{
    return (float4)(read_imagef(src, i + 0).x,
                    read_imagef(src, i + 1).x,
                    read_imagef(src, i + 2).x,
                    read_imagef(src, i + 3).x);
}

// Reference implementation of a 128-bit vector store. Each component of v
// represents a separate CL_R pixel and must be written to its own coordinate.
// The other channels are not stored by the CL_R image.
inline void ref_write4(write_only image1d_buffer_t dst, int i, float4 v)
{
    write_imagef(dst, i + 0, (float4)(v.s0, 0.0f, 0.0f, 0.0f));
    write_imagef(dst, i + 1, (float4)(v.s1, 0.0f, 0.0f, 0.0f));
    write_imagef(dst, i + 2, (float4)(v.s2, 0.0f, 0.0f, 0.0f));
    write_imagef(dst, i + 3, (float4)(v.s3, 0.0f, 0.0f, 0.0f));
}
#define IMG_READ4(src, i) ref_read4(src, (int)(i))
#define IMG_WRITE4(dst, i, v) ref_write4(dst, (int)(i), v)
#endif

// ============================================================================
// Vector load with fused K-dimension zero padding
// ============================================================================
// Preconditions:
//   The caller has already established that the input row and output tile
//   exist. q is the offset of a 4-pixel block within the logical input row,
//   and is always a multiple of 4 (q = tile*8 + chunk).
//
// Arguments (all in image pixels):
//   row_base : start coordinate of the current valid input row (row * P)
//   q        : requested vector's starting offset within the row
//   P        : number of valid pixels in each input row (K / 2)
//
// Returns a float4 containing up to four valid packed pixels, with missing
// pixels filled with zero. Reads never cross the current input row boundary.
// ============================================================================
inline float4 load4_padded(read_only image1d_buffer_t src,
                          uint row_base, uint q, uint P)
{
#if K_ALIGNMENT == 16
    // Fast path: K is a multiple of 16 FP16 elements, so P is a multiple
    // of 8 pixels. Every existing K-tile is full, and each requested
    // 4-pixel vector is aligned relative to the image base and in bounds.
    return IMG_READ4(src, row_base + q);
#elif K_ALIGNMENT == 8
    // P is a multiple of 4 pixels. The final K-tile may contain exactly
    // one valid vector, but a vector can never be partially valid.
    if (q < P)
        return IMG_READ4(src, row_base + q);
    return (float4)(0.0f);
#else
    // General even-K path. Initialize all components to zero so that any
    // unread components naturally become positive-zero FP16 padding.
    float4 v = (float4)(0.0f);

    // This vector is entirely outside the valid input K dimension.
    // Return before subtracting q from P to avoid unsigned underflow.
    if (q >= P)
        return v;

    const uint i = row_base + q;
    const uint remaining = P - q;

#if ALLOW_UNALIGNED_READ4
    // A complete vector fits within the current input row. This mode also
    // permits vector loads from rows whose starting pixel is not 4-aligned.
    if (remaining >= 4u)
        return IMG_READ4(src, i);

    // Partial vector: anchor the load at the end of the input row instead
    // of reading across the row boundary. This needs P >= 4 and support
    // for arbitrary starting pixel coordinates.
    // Example: P=11, q=8, remaining=3 -> read row pixels 7,8,9,10;
    // return the last three components followed by zero.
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
    // Aligned-read mode: a vector must have four valid pixels and start
    // at a pixel index divisible by four. Given a 16-byte aligned image
    // base, (i & 3u)==0 implies a 16-byte aligned byte address.
    // Note that q is always aligned, but row_base may not be if K%8!=0.
    if (remaining >= 4u && (i & 3u) == 0u)
        return IMG_READ4(src, i);
#endif

    // Safe scalar fallback for an unaligned full vector (aligned-read mode),
    // a partial vector, or an input row with fewer than four pixels.
    // remaining >= 1 because q < P was checked above. Each additional
    // read is issued only when the corresponding pixel actually exists.
    v.s0 = read_imagef(src, (int)i).x;
    if (remaining >= 2u) v.s1 = read_imagef(src, (int)(i + 1u)).x;
    if (remaining >= 3u) v.s2 = read_imagef(src, (int)(i + 2u)).x;
    if (remaining >= 4u) v.s3 = read_imagef(src, (int)(i + 3u)).x;
    return v;
#endif
}

// ============================================================================
// Main layout conversion kernel
// ============================================================================
WG_ATTR
__kernel void tilek16_vec4(
    read_only  image1d_buffer_t src,
    write_only image1d_buffer_t dst,
    const uint input_row, // R: number of valid input rows
    const uint P,         // K / 2: input row stride in pixels
    const uint S,         // Rp * 8: output K-tile stride in pixels
    const uint T)         // Kp / 16: number of allocated output K-tiles
{
    // ------------------------------------------------------------------------
    // Step 1. Obtain global coordinates.
    // x enumerates logical waves along the row dimension (64 IDs per wave).
    // y enumerates groups of 4*ILP consecutive K-tiles.
    // The dispatch must use zero global offsets and LWS.y = 1.
    // ------------------------------------------------------------------------
    const uint x = (uint)get_global_id(0);
    const uint y = (uint)get_global_id(1);

    // ------------------------------------------------------------------------
    // Step 2. Decode the logical Wave64 and output-major lane mapping.
    // Using global IDs makes the mapping independent of the physical LWS.
    // For all supported LWS values, work-group boundaries are wave-aligned.
    // ------------------------------------------------------------------------
    const uint lane = x & 63u; // x % 64: lane within the logical wave
    const uint wave = x >> 6;  // x / 64: logical wave along the row axis

    // Each wave covers 8 rows. Lane bits [3:1] select one of these rows.
    const uint row = (wave << 3) + ((lane >> 1) & 7u);

    // Lane bit [0] selects the first or second 128-bit block in a tile-row.
    // chunk is a pixel offset (0 or 4), corresponding to FP16 offset 0 or 8.
    const uint chunk = (lane & 1u) << 2;

    // Lane bits [5:4] select one of four K-tiles in the first ILP region.
    // The global y stride includes BOTH regions when ILP=2, ensuring that
    // different y indices cannot write overlapping output tiles.
    const uint tile0 = y * (4u * ILP) + (lane >> 4);

    // ------------------------------------------------------------------------
    // Step 3. Handle a partial final group of K-tiles.
    // A tile outside T does not exist in the output; it is not a padding
    // tile and must not be stored. Row/K padding INSIDE T is still written.
    // With ILP2, tile1 = tile0+4, so if tile0 is out of range, tile1 must
    // also be out of range. Early return is therefore safe in both modes.
    // There are no barriers or collective operations to constrain this return.
    // ------------------------------------------------------------------------
#if !TILES_EXACT
    if (tile0 >= T)
        return;
#endif

#if ILP == 2
    // The second independent vector region starts four K-tiles later.
    const uint tile1 = tile0 + 4u;
#if TILES_EXACT
    const bool valid1 = true;
#else
    // The first region may exist even when the second is outside T.
    const bool valid1 = tile1 < T;
#endif
#endif

    // ------------------------------------------------------------------------
    // Step 4. Calculate the first vector's input row offset and output index.
    // Each K-tile has eight packed pixels per row.
    //   q0   = tile0*8 + chunk
    //   dst0 = tile0*S + row*8 + chunk
    // Since S, row*8 and chunk are multiples of four, every vector store
    // starts at a 4-pixel boundary relative to the output image base.
    // ------------------------------------------------------------------------
    const uint q0 = (tile0 << 3) + chunk;
    const uint dst0 = tile0 * S + (row << 3) + chunk;

    // ------------------------------------------------------------------------
    // Step 5. Initialize the output payloads to zero.
    // A padded row skips all input reads but still executes the valid output
    // stores. K-dimension padding is handled by load4_padded.
    // ------------------------------------------------------------------------
    float4 v0 = (float4)(0.0f);
#if ILP == 2
    float4 v1 = (float4)(0.0f);
#endif

    // ------------------------------------------------------------------------
    // Step 6. Issue independent vector loads before the vector stores.
    // When ROW_ALIGNED is true, the compiler can remove the row check.
    // Both ILP regions share the same source row base.
    // ------------------------------------------------------------------------
#if !ROW_ALIGNED
    if (row < input_row)
#endif
    {
        const uint row_base = row * P;
        v0 = load4_padded(src, row_base, q0, P);
#if ILP == 2
        // Four K-tiles correspond to 4*8=32 pixels in the input row.
        // The second load is independent of the first loaded value.
        // No load is issued for a tile that does not exist in the output.
        if (valid1)
            v1 = load4_padded(src, row_base, q0 + 32u, P);
#endif
    }

    // ------------------------------------------------------------------------
    // Step 7. Write each existing 128-bit output block exactly once.
    // Consecutive lane pairs cover adjacent vector blocks of one tile-row.
    // Every 16-lane block covers 8 consecutive rows in one output K-tile.
    // There is no FP16 repacking, synchronization or inter-lane communication.
    // ------------------------------------------------------------------------
    IMG_WRITE4(dst, dst0, v0);
#if ILP == 2
    // The second region is separated by four output K-tile strides.
    // This preserves the same per-instruction coalescing as the first store.
    // ILP improves scheduling opportunities, not the minimum data traffic;
    // actual instruction scheduling and occupancy must be measured on-device.
    if (valid1)
        IMG_WRITE4(dst, dst0 + 4u * S, v1);
#endif
}
