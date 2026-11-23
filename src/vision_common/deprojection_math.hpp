#pragma once

/// @file
/// Per-pixel math shared by the CPU and CUDA backends, so both run the same code.

#include <cmath>
#include <cstdint>

#include "tauv_vision/vision_common/deprojection.hpp"

#ifdef __CUDACC__
#define ALWAYS_INLINE __host__ __device__ __forceinline__
#else
#define ALWAYS_INLINE inline
#endif

namespace tauv_vision {
namespace detail {

constexpr float kMmToM = 0.001f;

/**
 * @brief Reads one depth pixel.
 * @param[in] data   Raw depth image.
 * @param[in] format Pixel format.
 * @param[in] step   Row stride in bytes.
 * @param[in] u, v   Pixel column and row.
 * @return Depth in millimetres.
 */
ALWAYS_INLINE float readDepthMm(const uint8_t* data, DepthFormat format, size_t step, int u, int v) {
    const uint8_t* row = data + static_cast<size_t>(v) * step;
    switch (format) {
        case DepthFormat::kU16:
            return static_cast<float>(reinterpret_cast<const uint16_t*>(row)[u]);
        case DepthFormat::kS16:
            return static_cast<float>(reinterpret_cast<const int16_t*>(row)[u]);
        default:
            return reinterpret_cast<const float*>(row)[u];
    }
}

/**
 * @brief Deprojects one pixel to a camera-frame point.
 * @param[in] z    Depth, in any unit.
 * @param[in] u, v Pixel column and row.
 * @param[in] k    Intrinsics.
 * @param[out] out XYZ in the unit of z.
 */
ALWAYS_INLINE void deprojectPixel(float z, int u, int v, const Intrinsics& k, float* out) {
    out[0] = (static_cast<float>(u) - k.cx) * z / k.fx;
    out[1] = (static_cast<float>(v) - k.cy) * z / k.fy;
    out[2] = z;
}

/**
 * @brief Deprojects one pixel to a point in another frame.
 * @param[in] z_mm Depth in millimetres; 0 means no depth and gives NaN.
 * @param[in] u, v Pixel column and row.
 * @param[in] k    Intrinsics.
 * @param[in] t    Camera-to-target transform.
 * @param[out] out XYZ in metres.
 */
ALWAYS_INLINE void deprojectPixelToFrame(
    float z_mm, int u, int v, const Intrinsics& k, const Transform3x4& t, float* out) {
    // 0 = no return; NaN rather than a fake point at the camera origin.
    if (z_mm == 0.0f) {
        const float nan = __builtin_nanf("");
        out[0] = nan;
        out[1] = nan;
        out[2] = nan;
        return;
    }

    float p[3];
    deprojectPixel(z_mm * kMmToM, u, v, k, p);

    const float* m = t.m;
    out[0] = m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3];
    out[1] = m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7];
    out[2] = m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11];
}

/**
 * @brief Maps one coordinate to a debug image channel.
 * @param[in] value     Coordinate.
 * @param[in] min_value Coordinate mapped to 0.
 * @param[in] scale     255 / (max_value - min_value).
 * @return 0..255, clamped; 0 for NaN.
 */
ALWAYS_INLINE uint8_t normalizeChannel(float value, float min_value, float scale) {
    const float v = (value - min_value) * scale;
    if (!(v == v)) {  // NaN
        return 0;
    }
    return static_cast<uint8_t>(v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v));
}

constexpr uint8_t kKeep = 255;
constexpr uint8_t kRemove = 0;

/**
 * @brief Keep-mask value for one point.
 * @param[in] z     Point z; NaN (no depth) compares false, so it is kept.
 * @param[in] max_z Highest kept z.
 * @return kKeep or kRemove.
 */
ALWAYS_INLINE uint8_t keepValue(float z, float max_z) { return z > max_z ? kRemove : kKeep; }

/**
 * @brief One separable dilate (max) or erode (min) pass at one pixel.
 *
 * Covers a 1 x (2 * radius + 1) window; out-of-image pixels are skipped (OpenCV's default border).
 * @param[in] src           Mask, width * height bytes.
 * @param[in] width, height Mask size.
 * @param[in] u, v          Pixel column and row.
 * @param[in] radius        Half window size.
 * @param[in] horizontal    Along the row if true, else along the column.
 * @param[in] dilate        Dilate if true, else erode.
 * @return The filtered value.
 */
ALWAYS_INLINE uint8_t morphAt(const uint8_t* src,
                              int width,
                              int height,
                              int u,
                              int v,
                              int radius,
                              bool horizontal,
                              bool dilate) {
    uint8_t best = dilate ? 0 : 255;
    for (int d = -radius; d <= radius; ++d) {
        const int uu = horizontal ? u + d : u;
        const int vv = horizontal ? v : v + d;
        if (uu < 0 || uu >= width || vv < 0 || vv >= height) {
            continue;
        }
        const uint8_t x = src[vv * width + uu];
        best = dilate ? (x > best ? x : best) : (x < best ? x : best);
    }
    return best;
}

/**
 * @brief Whether a pixel lies on an image edge.
 * @param[in] u, v          Pixel column and row.
 * @param[in] width, height Image size.
 * @param[in] edge          Edge to test; kNone is never touched.
 * @return True if (u, v) is on edge.
 */
ALWAYS_INLINE bool onEdge(int u, int v, int width, int height, KeepEdge edge) {
    switch (edge) {
        case KeepEdge::kTop:
            return v == 0;
        case KeepEdge::kBottom:
            return v == height - 1;
        case KeepEdge::kLeft:
            return u == 0;
        case KeepEdge::kRight:
            return u == width - 1;
        default:
            return false;
    }
}

/**
 * @brief Copies one pixel, or zeroes it if the mask removes it.
 * @param[in] in              Source pixel.
 * @param[out] out            Destination pixel.
 * @param[in] bytes_per_pixel Pixel size in bytes.
 * @param[in] keep            Mask value for the pixel.
 */
ALWAYS_INLINE void applyMaskPixel(const uint8_t* in, uint8_t* out, int bytes_per_pixel, uint8_t keep) {
    for (int b = 0; b < bytes_per_pixel; ++b) {
        out[b] = keep ? in[b] : 0;
    }
}

}  // namespace detail
}  // namespace tauv_vision
