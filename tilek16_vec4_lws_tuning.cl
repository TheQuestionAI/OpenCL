// FP16 row-major -> [Ktile][padded_row][16]
// CL_R, CL_FLOAT image1d_buffer_t; two FP16 per image pixel.
// Assumes packed float image transfers preserve the FP16 bits.
// Wave64: 8 rows x 4 K-tiles per image instruction, output-major.
// LWS = (64|128|256, 1); global offset = NULL.
// GWS = (padded_row * 8, ceil(num_k_tiles / (4 * ILP))).
// Set USE_NATIVE_IMG4=1 and bind the native image intrinsics for performance.

#ifndef ILP
#define ILP 1
#endif
#ifndef K_ALIGNMENT
#define K_ALIGNMENT 2
#endif
#ifndef ROW_ALIGNED
#define ROW_ALIGNED 0
#endif
#ifndef TILES_EXACT
#define TILES_EXACT 0
#endif
#ifndef ALLOW_UNALIGNED_READ4
#define ALLOW_UNALIGNED_READ4 0
#endif
#ifndef USE_NATIVE_IMG4
#define USE_NATIVE_IMG4 0
#endif
#ifndef FIXED_LWS
#define FIXED_LWS 0
#endif

#if ILP != 1 && ILP != 2
#error ILP must be 1 or 2
#endif
#if K_ALIGNMENT != 2 && K_ALIGNMENT != 8 && K_ALIGNMENT != 16
#error K_ALIGNMENT must be 2, 8 or 16
#endif
#if FIXED_LWS != 0 && FIXED_LWS != 64 && FIXED_LWS != 128 && FIXED_LWS != 256
#error FIXED_LWS must be 0, 64, 128 or 256
#endif
#if FIXED_LWS
#define WG_ATTR __attribute__((reqd_work_group_size(FIXED_LWS, 1, 1)))
#else
#define WG_ATTR
#endif

// Native API is an adapter, not a standard OpenCL built-in.
// The default reference path is functional but not vectorized at ISA level.
#if USE_NATIVE_IMG4
#define IMG_READ4(src, i) img_read(src, (int)(i))
#define IMG_WRITE4(dst, i, v) img_write(dst, (int)(i), v)
#else
inline float4 ref_read4(read_only image1d_buffer_t src, int i)
{
    return (float4)(read_imagef(src, i + 0).x,
                    read_imagef(src, i + 1).x,
                    read_imagef(src, i + 2).x,
                    read_imagef(src, i + 3).x);
}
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

// All coordinates and strides are in 32-bit image pixels.
inline float4 load4_padded(read_only image1d_buffer_t src,
                          uint row_base, uint q, uint P)
{
#if K_ALIGNMENT == 16
    return IMG_READ4(src, row_base + q);
#elif K_ALIGNMENT == 8
    if (q < P)
        return IMG_READ4(src, row_base + q);
    return (float4)(0.0f);
#else
    float4 v = (float4)(0.0f);
    if (q >= P)
        return v;

    const uint i = row_base + q;
    const uint remaining = P - q;

#if ALLOW_UNALIGNED_READ4
    if (remaining >= 4u)
        return IMG_READ4(src, i);

    // End-anchored vector read; stays within the current input row.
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
    // Native vector reads require 16-byte alignment in this mode.
    // The image base must also be suitably aligned.
    if (remaining >= 4u && (i & 3u) == 0u)
        return IMG_READ4(src, i);
#endif

    // Safe scalar fallback for partial or unaligned input vectors.
    v.s0 = read_imagef(src, (int)i).x;
    if (remaining >= 2u) v.s1 = read_imagef(src, (int)(i + 1u)).x;
    if (remaining >= 3u) v.s2 = read_imagef(src, (int)(i + 2u)).x;
    if (remaining >= 4u) v.s3 = read_imagef(src, (int)(i + 3u)).x;
    return v;
#endif
}

WG_ATTR
__kernel void tilek16_vec4(
    read_only  image1d_buffer_t src,
    write_only image1d_buffer_t dst,
    const uint input_row,
    const uint P,  // input_k / 2
    const uint S,  // padded_row * 8
    const uint T)  // padded_k / 16
{
    const uint x = (uint)get_global_id(0);
    const uint y = (uint)get_global_id(1);

    const uint lane = x & 63u;
    const uint wave = x >> 6;
    const uint row = (wave << 3) + ((lane >> 1) & 7u);
    const uint chunk = (lane & 1u) << 2;
    const uint tile0 = y * (4u * ILP) + (lane >> 4);

#if !TILES_EXACT
    if (tile0 >= T)
        return;
#endif

#if ILP == 2
    const uint tile1 = tile0 + 4u;
#if TILES_EXACT
    const bool valid1 = true;
#else
    const bool valid1 = tile1 < T;
#endif
#endif

    const uint q0 = (tile0 << 3) + chunk;
    const uint dst0 = tile0 * S + (row << 3) + chunk;

    float4 v0 = (float4)(0.0f);
#if ILP == 2
    float4 v1 = (float4)(0.0f);
#endif

#if !ROW_ALIGNED
    if (row < input_row)
#endif
    {
        const uint row_base = row * P;
        v0 = load4_padded(src, row_base, q0, P);
#if ILP == 2
        if (valid1)
            v1 = load4_padded(src, row_base, q0 + 32u, P);
#endif
    }

    IMG_WRITE4(dst, dst0, v0);
#if ILP == 2
    if (valid1)
        IMG_WRITE4(dst, dst0 + 4u * S, v1);
#endif
}
