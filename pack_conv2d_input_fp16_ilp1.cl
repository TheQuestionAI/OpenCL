/*
 * Adreno 850 - FP16 MALU Conv2D Dynamic Input Packing (ILP1)
 *
 * Source FP16 layout:       [Hin][Win][Cin] == [S][Cin]
 * Destination FP16 layout:  [Cb][Sb][2][64][8]
 * Source image layout:      [S][Cin/2]
 * Destination image layout: [Cb][Sb][2][64][4]
 *
 * Both images: image1d_buffer_t, {CL_R, CL_FLOAT}.
 * A pixel contains two FP16 bit patterns, not a numerical FP32 value.
 *
 * Preconditions:
 *   S = Hin * Win > 0, Cin > 0, Cin % 2 == 0.
 *   Cb = ceil(Cin / 16), Sb = ceil(S / 64).
 *   Source width (pixels)      >= S * (Cin / 2).
 *   Destination width (pixels) >= Cb * Sb * 512.
 *   Compute allocation sizes in 64-bit host arithmetic. Both widths must
 *   fit the device image limit, and must be <= INT_MAX + 1 so every
 *   coordinate is representable by a signed int.
 *   Source and destination storage must not overlap.
 *   Use zero global_work_offset and exactly the 2D launch below.
 *
 * Alignment padding only: zero-fill spatial and channel tails.
 * Conv2D mathematical padding (top/bottom/left/right) is NOT performed.
 * No intermediate buffer, local memory, barrier or subgroup shuffle.
 *
 * Dispatch (host):
 *   const size_t S   = (size_t)Hin * Win;
 *   const size_t Cb  = (Cin + 15ull) / 16ull;
 *   const size_t Sb  = (S + 63ull) / 64ull;
 *   const size_t CV  = 2 * Cb;
 *   const size_t W   = PACK_WAVES_PER_WG; // Same as build option.
 *   const size_t LWS[2] = {64 * W, 1};
 *   const size_t GWS[2] = {((CV + W - 1) / W) * LWS[0], Sb};
 *   // Kernel arguments: input, output, (cl_uint)S, (cl_uint)Cin.
 *   clEnqueueNDRangeKernel(queue, kernel, 2, NULL, GWS, LWS, ...);
 *
 * Build options:
 *   -DPACK_WAVES_PER_WG=4  (default; also supports 1 or 2)
 *   -DPACK_USE_NATIVE_IMAGE_IO=0  (default: standard OpenCL reference)
 *   -DPACK_USE_NATIVE_IMAGE_IO=1  (native vector image I/O; see below)
 *
 * Native mode requires a platform-specific preamble/header supplying
 * the following functions or macros (names are adapter names, not
 * claims of public Qualcomm built-in signatures):
 *   uint  img_read_input1(read_only image1d_buffer_t, int);
 *   uint2 img_read_input2(read_only image1d_buffer_t, int);
 *   uint3 img_read_input3(read_only image1d_buffer_t, int);
 *   uint4 img_read_input4(read_only image1d_buffer_t, int);
 *   void  img_write_output4(write_only image1d_buffer_t, int, uint4);
 *   Optional: define PACK_WAVE64_ATTR to your verified wave64 attribute.
 *
 * Native reads must preserve all pixel bits, allow the specified number
 * of consecutive pixels, and accept arbitrary valid pixel coordinates
 * (including 4-byte-aligned but not 16-byte-aligned source addresses).
 * Native writes must preserve all four pixel bit patterns. Configure
 * the input read path to use L1, and the output path to use L2 as required.
 *
 * Standard reference mode uses 1 read_imagef per CL_R pixel and 4
 * write_imagef calls per destination vector. It does NOT guarantee native
 * vector instructions, cache routing, or arbitrary CL_FLOAT bit transport
 * (especially denormals and NaNs). Verify packed-bit round trips on device.
 * Avoid fast-math/finite-math flags for packed FP16 bit transport.
 *
 * The native path targets a physical wave of 64 contiguous local IDs.
 * Confirm wave size / local-ID mapping on the target compiler and driver.
 * Logical correctness of the scalar reference is independent of wave size.
 */

#ifndef PACK_WAVES_PER_WG
#define PACK_WAVES_PER_WG 4
#endif

#if PACK_WAVES_PER_WG != 1 && PACK_WAVES_PER_WG != 2 && PACK_WAVES_PER_WG != 4
#error PACK_WAVES_PER_WG must be 1, 2, or 4
#endif

#ifndef PACK_USE_NATIVE_IMAGE_IO
#define PACK_USE_NATIVE_IMAGE_IO 0
#endif

#ifndef PACK_WAVE64_ATTR
#define PACK_WAVE64_ATTR
#endif

#define PACK_WAVE_SIZE 64
#define PACK_WG_SIZE   (PACK_WAVE_SIZE * PACK_WAVES_PER_WG)

// -----------------------------------------------------------------------------
// Image I/O adapters. Every coordinate is a 32-bit image pixel index.
// -----------------------------------------------------------------------------
#if !PACK_USE_NATIVE_IMAGE_IO

static inline uint img_read_input1(
    read_only image1d_buffer_t image,
    const int coord)
{
    return as_uint(read_imagef(image, coord).x);
}

static inline uint2 img_read_input2(
    read_only image1d_buffer_t image,
    const int coord)
{
    return (uint2)(img_read_input1(image, coord),
                   img_read_input1(image, coord + 1));
}

static inline uint3 img_read_input3(
    read_only image1d_buffer_t image,
    const int coord)
{
    return (uint3)(img_read_input1(image, coord),
                   img_read_input1(image, coord + 1),
                   img_read_input1(image, coord + 2));
}

static inline uint4 img_read_input4(
    read_only image1d_buffer_t image,
    const int coord)
{
    return (uint4)(img_read_input1(image, coord),
                   img_read_input1(image, coord + 1),
                   img_read_input1(image, coord + 2),
                   img_read_input1(image, coord + 3));
}

static inline void img_write_output4(
    write_only image1d_buffer_t image,
    const int coord,
    const uint4 data)
{
    write_imagef(image, coord,     (float4)(as_float(data.s0), 0.0f, 0.0f, 1.0f));
    write_imagef(image, coord + 1, (float4)(as_float(data.s1), 0.0f, 0.0f, 1.0f));
    write_imagef(image, coord + 2, (float4)(as_float(data.s2), 0.0f, 0.0f, 1.0f));
    write_imagef(image, coord + 3, (float4)(as_float(data.s3), 0.0f, 0.0f, 1.0f));
}

#endif // !PACK_USE_NATIVE_IMAGE_IO

// Load exactly the valid pixels. Never read into the next spatial row.
// The channel-tail condition is uniform within each logical 64-lane wave.
// In native mode every nonempty case requires one image read instruction
// if the corresponding adapter lowers to the requested hardware intrinsic.
static inline uint4 pack_load_vector(
    read_only image1d_buffer_t input,
    const int src_coord,
    const uint valid_pixels)
{
    switch (valid_pixels)
    {
        case 4u:
            return img_read_input4(input, src_coord);
        case 3u:
            return (uint4)(img_read_input3(input, src_coord), 0u);
        case 2u:
            return (uint4)(img_read_input2(input, src_coord), 0u, 0u);
        case 1u:
            return (uint4)(img_read_input1(input, src_coord), 0u, 0u, 0u);
        default:
            return (uint4)(0u);
    }
}

// -----------------------------------------------------------------------------
// ILP1: one work-item -> one vector (8 FP16 / 4 pixels / 16 bytes).
//       one wave      -> one plane  (64 positions / 1024 bytes).
//       two waves     -> one packed 64x16 FP16 tile (2048 bytes).
// -----------------------------------------------------------------------------
PACK_WAVE64_ATTR
__attribute__((reqd_work_group_size(PACK_WG_SIZE, 1, 1)))
__kernel void pack_conv2d_input_fp16_ilp1(
    read_only  image1d_buffer_t input,
    write_only image1d_buffer_t output,
    const uint spatial_size,
    const uint cin)
{
    // 1. Logical wave mapping (64 consecutive local IDs per wave).
    const uint lid  = (uint)get_local_id(0);
    const uint lane = lid & 63u;
    const uint wave = lid >> 6;

    const uint cin_pixels = cin >> 1;
    const uint Cb = ((cin - 1u) >> 4) + 1u;
    const uint Sb = ((spatial_size - 1u) >> 6) + 1u;

    // Adjacent waves process adjacent channel vectors for the same sb.
    const uint sb = (uint)get_group_id(1);
    const uint cv = (uint)get_group_id(0) * PACK_WAVES_PER_WG + wave;

    // Extra dispatch waves do not own any destination plane.
    if (cv >= (Cb << 1))
        return;

    const uint cb = cv >> 1;
    const uint v  = cv & 1u;
    const uint s  = (sb << 6) + lane;

    // 2. Destination: [Cb][Sb][2][64][4] in image pixels.
    // Each lane owns 4 consecutive pixels; no stores overlap.
    const uint dst_coord = ((cb * Sb + sb) << 9)
                         + (v << 8)
                         + (lane << 2);

    // 3. Source channel vector and channel-tail handling.
    // cv * 4 pixels = cv * 8 FP16 elements.
    const uint src_channel = cv << 2;
    const uint valid_pixels = (src_channel < cin_pixels)
        ? min(4u, cin_pixels - src_channel)
        : 0u;

    uint4 data = (uint4)(0u);

    // 4. Fused spatial and channel alignment padding.
    // No read for padded spatial positions or fully padded channel planes.
    if (s < spatial_size && valid_pixels != 0u)
    {
        const uint src_coord = s * cin_pixels + src_channel;
        data = pack_load_vector(input, (int)src_coord, valid_pixels);
    }

    // 5. Always initialize all four destination pixels, including tails.
    // Native mode: a full wave writes a contiguous 1024-byte region.
    img_write_output4(output, (int)dst_coord, data);
}
