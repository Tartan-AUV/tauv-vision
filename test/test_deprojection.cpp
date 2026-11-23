#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "tauv_vision/vision_common/deprojection.hpp"

using tauv_vision::Deprojector;
using tauv_vision::Intrinsics;
using tauv_vision::Transform3x4;

namespace {

constexpr int kWidth = 64;
constexpr int kHeight = 40;
constexpr Intrinsics kK{400.0f, 410.0f, 31.5f, 19.5f};

// 90 deg yaw plus a translation, so a swapped row/column would show up.
// clang-format off
constexpr Transform3x4 kCamToOdom{{0, -1, 0,  1.5f,
                                   1,  0, 0, -2.0f,
                                   0,  0, 1,  0.25f}};
// clang-format on

/// @return Random test depth in millimetres, with some no-depth pixels.
std::vector<float> makeDepth() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> mm(200.0f, 8000.0f);
    std::vector<float> depth(kWidth * kHeight);
    for (size_t i = 0; i < depth.size(); ++i) {
        depth[i] = (i % 11 == 0) ? 0.0f : std::round(mm(rng));  // sprinkle "no return" pixels
    }
    return depth;
}

/**
 * @brief Expects two arrays to match within tol, NaN matching NaN.
 * @param[in] a   Actual values.
 * @param[in] b   Expected values.
 * @param[in] tol Absolute tolerance.
 */
void expectNear(const std::vector<float>& a, const std::vector<float>& b, float tol) {
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(b[i])) {
            EXPECT_TRUE(std::isnan(a[i])) << "index " << i;
        } else {
            EXPECT_NEAR(a[i], b[i], tol) << "index " << i;
        }
    }
}

/**
 * @brief Reference deprojection, written independently of deprojection_math.hpp.
 * @param[in] depth   Depth in millimetres.
 * @param[out] cam_mm Camera-frame points in millimetres.
 * @param[out] odom_m Odom-frame points in metres (NaN for no depth).
 */
void reference(const std::vector<float>& depth,
               std::vector<float>& cam_mm,
               std::vector<float>& odom_m) {
    cam_mm.resize(depth.size() * 3);
    odom_m.resize(depth.size() * 3);
    for (int v = 0; v < kHeight; ++v) {
        for (int u = 0; u < kWidth; ++u) {
            const int i = v * kWidth + u;
            const float z = depth[i];
            const float p[3] = {(u - kK.cx) * z / kK.fx, (v - kK.cy) * z / kK.fy, z};
            for (int c = 0; c < 3; ++c) {
                cam_mm[3 * i + c] = p[c];
            }
            for (int r = 0; r < 3; ++r) {
                const float* m = kCamToOdom.m + 4 * r;
                odom_m[3 * i + r] = z == 0.0f ? NAN
                                              : m[0] * p[0] * 1e-3f + m[1] * p[1] * 1e-3f +
                                                    m[2] * p[2] * 1e-3f + m[3];
            }
        }
    }
}

using tauv_vision::DepthFormat;

/**
 * @brief Uploads float depth with a packed stride.
 * @param[in,out] d         Backend.
 * @param[in] depth         Depth in millimetres.
 * @param[in] width, height Image size.
 */
void setFloatDepth(Deprojector& d, const std::vector<float>& depth, int width, int height) {
    d.setDepth(depth.data(), DepthFormat::kF32, width, height, width * sizeof(float));
}

/**
 * @brief Runs both deprojections on a backend.
 * @param[in,out] d   Backend.
 * @param[in] depth   Depth in millimetres.
 * @param[out] cam_mm Camera-frame points.
 * @param[out] odom_m Odom-frame points.
 */
void run(Deprojector& d,
         const std::vector<float>& depth,
         std::vector<float>& cam_mm,
         std::vector<float>& odom_m) {
    cam_mm.assign(depth.size() * 3, -1.0f);
    odom_m.assign(depth.size() * 3, -1.0f);
    setFloatDepth(d, depth, kWidth, kHeight);
    d.deprojectToCameraMm(kK);
    d.downloadPoints(cam_mm.data());
    d.deprojectToFrame(kK, kCamToOdom);
    d.downloadPoints(odom_m.data());
}

// A bgr8-like test image with a padded row stride, to exercise step handling.
constexpr int kBpp = 3;
constexpr size_t kImageStep = kWidth * kBpp + 8;

/// @return A bgr8-like image with stride kImageStep and no zero bytes.
std::vector<uint8_t> makeImage() {
    std::vector<uint8_t> image(kImageStep * kHeight);
    for (size_t i = 0; i < image.size(); ++i) {
        image[i] = static_cast<uint8_t>(1 + i % 250);  // never 0, so masking is visible
    }
    return image;
}

/**
 * @brief Runs every derived output on a backend for the odom-frame points.
 * @param[in,out] d       Backend.
 * @param[in] depth       Depth in millimetres.
 * @param[in] max_z       Keep-mask threshold.
 * @param[in] close_size  Closing size.
 * @param[out] normalized Normalized point image.
 * @param[out] mask       Keep mask.
 * @param[out] masked     makeImage() with the mask applied.
 * @param[in] edge        Connectivity edge.
 */
void derived(Deprojector& d,
             const std::vector<float>& depth,
             float max_z,
             int close_size,
             std::vector<uint8_t>& normalized,
             std::vector<uint8_t>& mask,
             std::vector<uint8_t>& masked,
             tauv_vision::KeepEdge edge = tauv_vision::KeepEdge::kNone) {
    setFloatDepth(d, depth, kWidth, kHeight);
    d.deprojectToFrame(kK, kCamToOdom);
    normalized.assign(kWidth * kHeight * 3, 0);
    d.normalizePoints(-1.0f, 1.0f, normalized.data());
    tauv_vision::KeepMaskOptions options;
    options.max_z = max_z;
    options.close_size = close_size;
    options.edge = edge;
    d.buildKeepMask(options);
    mask.assign(kWidth * kHeight, 1);
    d.downloadMask(mask.data());
    const auto image = makeImage();
    masked.assign(image.size(), 1);
    d.applyMask(image.data(), kImageStep, kBpp, masked.data());
}

/**
 * @brief Naive closing over the full (2r+1)^2 window, skipping out-of-image pixels.
 *
 * Written independently of the separable implementation.
 * @param[in] mask   Input mask.
 * @param[in] radius Half window size.
 * @return Closed mask.
 */
std::vector<uint8_t> referenceClose(const std::vector<uint8_t>& mask, int radius) {
    auto pass = [&](const std::vector<uint8_t>& in, bool dilate) {
        std::vector<uint8_t> out(in.size());
        for (int v = 0; v < kHeight; ++v) {
            for (int u = 0; u < kWidth; ++u) {
                int best = dilate ? 0 : 255;
                for (int dv = -radius; dv <= radius; ++dv) {
                    for (int du = -radius; du <= radius; ++du) {
                        const int uu = u + du, vv = v + dv;
                        if (uu < 0 || uu >= kWidth || vv < 0 || vv >= kHeight) continue;
                        const int x = in[vv * kWidth + uu];
                        best = dilate ? std::max(best, x) : std::min(best, x);
                    }
                }
                out[v * kWidth + u] = static_cast<uint8_t>(best);
            }
        }
        return out;
    };
    return pass(pass(mask, true), false);
}

}  // namespace

TEST(Deprojection, CpuMatchesReference) {
    const auto depth = makeDepth();
    std::vector<float> ref_cam, ref_odom, cam, odom;
    reference(depth, ref_cam, ref_odom);

    auto cpu = tauv_vision::makeCpuDeprojector();
    run(*cpu, depth, cam, odom);

    expectNear(cam, ref_cam, 1e-2f);
    expectNear(odom, ref_odom, 1e-5f);
}

TEST(Deprojection, U16DepthMatchesFloat) {
    const auto depth = makeDepth();
    std::vector<uint16_t> depth_u16(depth.begin(), depth.end());
    auto cpu = tauv_vision::makeCpuDeprojector();

    std::vector<float> from_float, from_u16(depth.size() * 3);
    std::vector<float> unused;
    run(*cpu, depth, unused, from_float);
    cpu->setDepth(depth_u16.data(), DepthFormat::kU16, kWidth, kHeight, kWidth * 2);
    cpu->deprojectToFrame(kK, kCamToOdom);
    cpu->downloadPoints(from_u16.data());
    expectNear(from_u16, from_float, 0.0f);
}

TEST(Deprojection, MaskRemovesOnlyPointsAboveZ) {
    const auto depth = makeDepth();
    std::vector<float> ref_cam, ref_odom;
    reference(depth, ref_cam, ref_odom);
    const float max_z = 0.25f + 2.0f;  // odom z = depth_m + 0.25, so this cuts depth > 2 m

    auto cpu = tauv_vision::makeCpuDeprojector();
    std::vector<uint8_t> normalized, mask, masked;
    derived(*cpu, depth, max_z, /*close_size=*/0, normalized, mask, masked);
    const auto image = makeImage();

    int removed = 0;
    for (int v = 0; v < kHeight; ++v) {
        for (int u = 0; u < kWidth; ++u) {
            const float z = ref_odom[3 * (v * kWidth + u) + 2];
            const size_t o = v * kImageStep + u * kBpp;
            const bool expect_removed = z > max_z;  // NaN (no depth) is kept
            removed += expect_removed;
            ASSERT_EQ(mask[v * kWidth + u], expect_removed ? 0 : 255) << u << "," << v;
            for (int b = 0; b < kBpp; ++b) {
                ASSERT_EQ(masked[o + b], expect_removed ? 0 : image[o + b]) << u << "," << v;
            }
        }
    }
    EXPECT_GT(removed, 0);
    EXPECT_LT(removed, kWidth * kHeight);
}

TEST(Deprojection, ClosingMatchesNaiveReference) {
    const auto depth = makeDepth();
    auto cpu = tauv_vision::makeCpuDeprojector();
    std::vector<uint8_t> normalized, open_mask, closed_mask, masked;
    derived(*cpu, depth, 2.25f, 0, normalized, open_mask, masked);
    derived(*cpu, depth, 2.25f, 5, normalized, closed_mask, masked);

    EXPECT_EQ(closed_mask, referenceClose(open_mask, 2));
    // Closing only ever adds kept pixels, and here it must actually fill some.
    int filled = 0;
    for (size_t i = 0; i < open_mask.size(); ++i) {
        ASSERT_GE(closed_mask[i], open_mask[i]);
        filled += closed_mask[i] != open_mask[i];
    }
    EXPECT_GT(filled, 0);

    // An even size behaves as the next odd size.
    std::vector<uint8_t> even_mask;
    derived(*cpu, depth, 2.25f, 4, normalized, even_mask, masked);
    EXPECT_EQ(even_mask, closed_mask);
}

TEST(Deprojection, CudaMatchesCpu) {
    auto gpu = tauv_vision::makeCudaDeprojector();
    if (!gpu) {
        GTEST_SKIP() << "CUDA not built in or no device visible";
    }
    auto cpu = tauv_vision::makeCpuDeprojector();
    const auto depth = makeDepth();

    std::vector<float> cpu_cam, cpu_odom, gpu_cam, gpu_odom;
    run(*cpu, depth, cpu_cam, cpu_odom);
    run(*gpu, depth, gpu_cam, gpu_odom);
    expectNear(gpu_cam, cpu_cam, 1e-2f);
    expectNear(gpu_odom, cpu_odom, 1e-5f);

    std::vector<uint8_t> cpu_norm, cpu_mask, cpu_masked, gpu_norm, gpu_mask, gpu_masked;
    derived(*cpu, depth, 2.25f, 5, cpu_norm, cpu_mask, cpu_masked, tauv_vision::KeepEdge::kTop);
    derived(*gpu, depth, 2.25f, 5, gpu_norm, gpu_mask, gpu_masked, tauv_vision::KeepEdge::kTop);
    int norm_diff = 0;
    for (size_t i = 0; i < cpu_norm.size(); ++i) {
        // GPU float rounding may land one count off at a truncation boundary.
        norm_diff += std::abs(cpu_norm[i] - gpu_norm[i]) > 1;
    }
    EXPECT_EQ(norm_diff, 0);
    EXPECT_EQ(gpu_mask, cpu_mask);
    EXPECT_EQ(gpu_masked, cpu_masked);  // includes the zeroed row padding

    // Frames of a different size must reuse/grow the device buffers correctly.
    std::vector<float> small(kWidth * 2, 1000.0f), out(small.size() * 3);
    setFloatDepth(*gpu, small, kWidth, 2);
    gpu->deprojectToCameraMm(kK);
    gpu->downloadPoints(out.data());
    EXPECT_FLOAT_EQ(out[2], 1000.0f);
}

// ---------------------------------------------------------------------------
// Edge-connectivity fill. Patterns are drawn as depth: with kCamToOdom, odom
// z = depth_m + 0.25, so 1 m is kept and 3 m is removed at max_z = 2.25.
// ---------------------------------------------------------------------------
namespace {

using tauv_vision::KeepEdge;

constexpr float kKeepMm = 1000.0f;
constexpr float kRemoveMm = 3000.0f;

/**
 * @brief Builds depth from an ASCII pattern.
 * @param[in] rows '#' = removed (above the surface), 'n' = no depth, anything else = kept.
 * @return Depth in millimetres, kWidth x kHeight.
 */
std::vector<float> depthFromPattern(const std::vector<std::string>& rows) {
    std::vector<float> depth(kWidth * kHeight, kKeepMm);
    for (int v = 0; v < kHeight && v < static_cast<int>(rows.size()); ++v) {
        for (int u = 0; u < kWidth && u < static_cast<int>(rows[v].size()); ++u) {
            const char c = rows[v][u];
            depth[v * kWidth + u] = c == '#' ? kRemoveMm : (c == 'n' ? 0.0f : kKeepMm);
        }
    }
    return depth;
}

/**
 * @brief Builds the keep mask for a pattern depth, with connectivity to edge.
 * @param[in,out] d Backend.
 * @param[in] depth Depth from depthFromPattern.
 * @param[in] edge  Connectivity edge.
 * @return Keep mask.
 */
std::vector<uint8_t> fillMask(Deprojector& d,
                              const std::vector<float>& depth,
                              KeepEdge edge) {
    setFloatDepth(d, depth, kWidth, kHeight);
    d.deprojectToFrame(kK, kCamToOdom);
    tauv_vision::KeepMaskOptions options;
    options.max_z = 2.25f;
    options.edge = edge;
    d.buildKeepMask(options);
    std::vector<uint8_t> mask(kWidth * kHeight);
    d.downloadMask(mask.data());
    return mask;
}

/// @return The CPU backend, plus CUDA when available.
std::vector<std::unique_ptr<Deprojector>> backends() {
    std::vector<std::unique_ptr<Deprojector>> out;
    out.push_back(tauv_vision::makeCpuDeprojector());
    if (auto gpu = tauv_vision::makeCudaDeprojector()) {
        out.push_back(std::move(gpu));
    }
    return out;
}

/// @return True if the mask keeps pixel (u, v).
bool kept(const std::vector<uint8_t>& mask, int u, int v) { return mask[v * kWidth + u] == 255; }

}  // namespace

TEST(KeepConnected, EnclosedIslandIsRemoved) {
    // A removed ring in the middle; its inside is enclosed, its outside reaches the top.
    std::vector<std::string> rows(kHeight, std::string(kWidth, '.'));
    for (int v = 10; v <= 30; ++v) {
        for (int u = 20; u <= 40; ++u) {
            if (v == 10 || v == 30 || u == 20 || u == 40) rows[v][u] = '#';
        }
    }
    const auto depth = depthFromPattern(rows);
    for (auto& d : backends()) {
        const auto mask = fillMask(*d, depth, KeepEdge::kTop);
        EXPECT_FALSE(kept(mask, 30, 20)) << d->name() << ": island inside the ring";
        EXPECT_TRUE(kept(mask, 5, 35)) << d->name() << ": outside the ring";
        EXPECT_FALSE(kept(mask, 20, 10)) << d->name() << ": the ring itself";
    }
}

TEST(KeepConnected, BandCutsOffTheFarSide) {
    // A full-width removed band at row 12: below it is enclosed by the band and
    // the left, right and bottom edges, so with edge=top it goes; edge=bottom flips it.
    std::vector<std::string> rows(kHeight, std::string(kWidth, '.'));
    rows[12] = std::string(kWidth, '#');
    const auto depth = depthFromPattern(rows);
    for (auto& d : backends()) {
        auto mask = fillMask(*d, depth, KeepEdge::kTop);
        EXPECT_TRUE(kept(mask, 10, 5)) << d->name();
        EXPECT_FALSE(kept(mask, 10, 30)) << d->name();
        mask = fillMask(*d, depth, KeepEdge::kBottom);
        EXPECT_FALSE(kept(mask, 10, 5)) << d->name();
        EXPECT_TRUE(kept(mask, 10, 30)) << d->name();
        mask = fillMask(*d, depth, KeepEdge::kNone);
        EXPECT_TRUE(kept(mask, 10, 5)) << d->name();
        EXPECT_TRUE(kept(mask, 10, 30)) << d->name();
    }
}

TEST(KeepConnected, SerpentineCorridorReachesAllTheWay) {
    // Horizontal walls with gaps alternating left/right make one long winding
    // corridor from the top to the bottom: needs many sweep passes to converge.
    std::vector<std::string> rows(kHeight, std::string(kWidth, '.'));
    for (int v = 2; v < kHeight; v += 2) {
        rows[v] = std::string(kWidth, '#');
        rows[v][(v / 2) % 2 ? 0 : kWidth - 1] = '.';
    }
    const auto depth = depthFromPattern(rows);
    for (auto& d : backends()) {
        const auto mask = fillMask(*d, depth, KeepEdge::kTop);
        EXPECT_TRUE(kept(mask, kWidth / 2, kHeight - 1)) << d->name() << ": end of corridor";
        // Seal the last gap: the final strip becomes enclosed.
        auto sealed_rows = rows;
        const int last_wall = (kHeight - 1) / 2 * 2;
        sealed_rows[last_wall] = std::string(kWidth, '#');
        const auto sealed = fillMask(*d, depthFromPattern(sealed_rows), KeepEdge::kTop);
        EXPECT_FALSE(kept(sealed, kWidth / 2, kHeight - 1)) << d->name() << ": sealed strip";
        EXPECT_TRUE(kept(sealed, kWidth / 2, last_wall - 1)) << d->name();
    }
}
