/// @file
/// CPU fallback backend, sharing per-pixel math with CUDA (deprojection_math.hpp).

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <vector>

#include "deprojection_math.hpp"
#include "tauv_vision/vision_common/deprojection.hpp"

namespace tauv_vision {

namespace {

/// @brief Deprojector that runs every step on the CPU. Overrides are documented on Deprojector.
class CpuDeprojector : public Deprojector {
   public:
    std::string name() const override { return "cpu"; }

    void setDepth(
        const void* data, DepthFormat format, int width, int height, size_t step) override {
        width_ = width;
        height_ = height;
        depth_mm_.resize(static_cast<size_t>(width) * height);
        const auto* bytes = static_cast<const uint8_t*>(data);
        for (int v = 0; v < height; ++v) {
            for (int u = 0; u < width; ++u) {
                depth_mm_[v * width + u] = detail::readDepthMm(bytes, format, step, u, v);
            }
        }
        xyz_.resize(depth_mm_.size() * 3);
    }

    void deprojectToCameraMm(const Intrinsics& k) override {
        forEachPixel([&](int i, int u, int v) {
            detail::deprojectPixel(depth_mm_[i], u, v, k, &xyz_[3 * i]);
        });
    }

    void deprojectToFrame(const Intrinsics& k, const Transform3x4& cam_to_target) override {
        forEachPixel([&](int i, int u, int v) {
            detail::deprojectPixelToFrame(depth_mm_[i], u, v, k, cam_to_target, &xyz_[3 * i]);
        });
    }

    void downloadPoints(float* xyz_out) override {
        std::memcpy(xyz_out, xyz_.data(), xyz_.size() * sizeof(float));
    }

    void normalizePoints(float min_value, float max_value, uint8_t* rgb8_out) override {
        const float scale = 255.0f / (max_value - min_value);
        for (size_t i = 0; i < xyz_.size(); ++i) {
            rgb8_out[i] = detail::normalizeChannel(xyz_[i], min_value, scale);
        }
    }

    void buildKeepMask(const KeepMaskOptions& options) override {
        mask_.resize(static_cast<size_t>(width_) * height_);
        forEachPixel([&](int i, int, int) {
            mask_[i] = detail::keepValue(xyz_[3 * i + 2], options.max_z);
        });

        const int radius = options.close_size / 2;
        if (radius >= 1) {
            // Closing = dilate then erode, each as a row pass then a column pass.
            tmp_.resize(mask_.size());
            for (const bool dilate : {true, false}) {
                forEachPixel([&](int i, int u, int v) {
                    tmp_[i] =
                        detail::morphAt(mask_.data(), width_, height_, u, v, radius, true, dilate);
                });
                forEachPixel([&](int i, int u, int v) {
                    mask_[i] =
                        detail::morphAt(tmp_.data(), width_, height_, u, v, radius, false, dilate);
                });
            }
        }

        if (options.edge != KeepEdge::kNone) {
            keepConnectedTo(options.edge);
        }
    }

    void downloadMask(uint8_t* mask_out) override {
        std::memcpy(mask_out, mask_.data(), mask_.size());
    }

    void applyMask(const uint8_t* image, size_t step, int bytes_per_pixel, uint8_t* out) override {
        const size_t row_bytes = static_cast<size_t>(width_) * bytes_per_pixel;
        if (step != row_bytes) {
            for (int v = 0; v < height_; ++v) {
                std::memset(out + v * step + row_bytes, 0, step - row_bytes);
            }
        }
        forEachPixel([&](int i, int u, int v) {
            const size_t offset = static_cast<size_t>(v) * step + u * bytes_per_pixel;
            detail::applyMaskPixel(image + offset, out + offset, bytes_per_pixel, mask_[i]);
        });
    }

   private:
    /**
     * @brief Keeps only the kept pixels 4-connected to an edge (exact BFS flood fill).
     * @param[in] edge Edge whose kept pixels seed the fill; must not be kNone.
     */
    void keepConnectedTo(KeepEdge edge) {
        tmp_.assign(mask_.size(), 0);  // reached
        std::deque<int> queue;
        forEachPixel([&](int i, int u, int v) {
            if (mask_[i] && detail::onEdge(u, v, width_, height_, edge)) {
                tmp_[i] = 1;
                queue.push_back(i);
            }
        });
        while (!queue.empty()) {
            const int i = queue.front();
            queue.pop_front();
            const int u = i % width_;
            const int v = i / width_;
            const int neighbours[4][2] = {{u - 1, v}, {u + 1, v}, {u, v - 1}, {u, v + 1}};
            for (const auto& n : neighbours) {
                if (n[0] < 0 || n[0] >= width_ || n[1] < 0 || n[1] >= height_) {
                    continue;
                }
                const int j = n[1] * width_ + n[0];
                if (mask_[j] && !tmp_[j]) {
                    tmp_[j] = 1;
                    queue.push_back(j);
                }
            }
        }
        for (size_t i = 0; i < mask_.size(); ++i) {
            mask_[i] = tmp_[i] ? detail::kKeep : detail::kRemove;
        }
    }

    /**
     * @brief Calls f for every pixel in row-major order.
     * @param[in] f Callable taking (index, u, v).
     */
    template <typename F>
    void forEachPixel(F&& f) {
        for (int v = 0; v < height_; ++v) {
            for (int u = 0; u < width_; ++u) {
                f(v * width_ + u, u, v);
            }
        }
    }

    std::vector<float> depth_mm_;
    std::vector<float> xyz_;
    std::vector<uint8_t> mask_;
    std::vector<uint8_t> tmp_;
    int width_ = 0;
    int height_ = 0;
};

}  // namespace

std::unique_ptr<Deprojector> makeCpuDeprojector() { return std::make_unique<CpuDeprojector>(); }

#ifndef TAUV_VISION_HAS_CUDA
std::unique_ptr<Deprojector> makeCudaDeprojector() { return nullptr; }
#endif

std::unique_ptr<Deprojector> makeDeprojector(bool prefer_gpu) {
    if (prefer_gpu) {
        if (auto gpu = makeCudaDeprojector()) {
            return gpu;
        }
    }
    return makeCpuDeprojector();
}

}  // namespace tauv_vision
