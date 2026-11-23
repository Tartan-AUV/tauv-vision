#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace tauv_vision {

/// Pinhole intrinsics in pixels.
struct Intrinsics {
    float fx;
    float fy;
    float cx;
    float cy;
};

/// Rigid transform: the top three rows of a row-major 4x4 matrix.
struct Transform3x4 {
    float m[12];
};

/// Raw image edge (before display rotation) that kept regions must connect to.
enum class KeepEdge : int { kNone = 0, kTop = 1, kBottom = 2, kLeft = 3, kRight = 4 };

/// Settings for Deprojector::buildKeepMask.
struct KeepMaskOptions {
    float max_z = 0.0f;               ///< Points with z above this are removed.
    int close_size = 0;               ///< Closing square side; <= 1 skips closing.
    KeepEdge edge = KeepEdge::kNone;  ///< Connectivity edge; kNone disables.
};

/// Pixel format of a single-channel depth image in millimetres.
enum class DepthFormat : int { kU16 = 0, kS16 = 1, kF32 = 2 };

/**
 * @brief Deprojects a depth image to one XYZ point per pixel and derives images from them.
 *
 * The CUDA backend keeps all intermediate data on the GPU. Per frame: setDepth ->
 * deprojectTo* -> downloadPoints / normalizePoints / buildKeepMask -> downloadMask / applyMask.
 */
class Deprojector {
   public:
    /// @brief Releases backend resources.
    virtual ~Deprojector() = default;

    /// @return Backend name for logging, e.g. "cpu" or "cuda (<device>)".
    virtual std::string name() const = 0;

    /**
     * @brief Uploads a depth image and converts it to millimetres.
     * @param[in] data   Raw depth pixels; 0 means no depth.
     * @param[in] format Pixel format of data.
     * @param[in] width  Image width in pixels.
     * @param[in] height Image height in pixels.
     * @param[in] step   Row stride in bytes.
     */
    virtual void setDepth(const void* data, DepthFormat format, int width, int height, size_t step) = 0;

    /**
     * @brief Deprojects the depth to camera-frame points in millimetres.
     * @param[in] k Camera intrinsics. Pixels with no depth map to the origin.
     */
    virtual void deprojectToCameraMm(const Intrinsics& k) = 0;

    /**
     * @brief Deprojects the depth to points in metres in another frame.
     * @param[in] k             Camera intrinsics.
     * @param[in] cam_to_target Camera-to-target transform. Pixels with no depth become NaN.
     */
    virtual void deprojectToFrame(const Intrinsics& k, const Transform3x4& cam_to_target) = 0;

    /// @brief Copies the latest points out.
    /// @param[out] xyz_out width * height * 3 floats, interleaved, row-major.
    virtual void downloadPoints(float* xyz_out) = 0;

    /**
     * @brief Renders the latest points as a packed rgb8 image.
     * @param[in] min_value Coordinate mapped to 0.
     * @param[in] max_value Coordinate mapped to 255; NaN also maps to 0.
     * @param[out] rgb8_out width * height * 3 bytes.
     */
    virtual void normalizePoints(float min_value, float max_value, uint8_t* rgb8_out) = 0;

    /**
     * @brief Builds the keep mask from the latest points.
     *
     * 255 (kept) where z <= max_z or z is NaN, else 0. The mask is then closed with a
     * close_size square (even sizes round up; OpenCV's default border) and, unless edge is
     * kNone, reduced to the pixels 4-connected to edge.
     * @param[in] options Threshold, closing and connectivity settings.
     */
    virtual void buildKeepMask(const KeepMaskOptions& options) = 0;

    /// @brief Copies the latest mask out.
    /// @param[out] mask_out width * height bytes, row-major.
    virtual void downloadMask(uint8_t* mask_out) = 0;

    /**
     * @brief Copies an image, zeroing the pixels the latest mask removes and any row padding.
     * @param[in] image           Same size as the depth image.
     * @param[in] step            Row stride of image and out, in bytes.
     * @param[in] bytes_per_pixel Bytes per packed pixel.
     * @param[out] out            Output with the same layout as image.
     */
    virtual void applyMask(const uint8_t* image, size_t step, int bytes_per_pixel, uint8_t* out) = 0;
};

/// @return A CPU deprojector.
std::unique_ptr<Deprojector> makeCpuDeprojector();

/// @return A CUDA deprojector, or nullptr if CUDA wasn't built in or no device is visible.
std::unique_ptr<Deprojector> makeCudaDeprojector();

/// @param[in] prefer_gpu Use CUDA when available.
/// @return A CUDA deprojector if preferred and available, otherwise a CPU one.
std::unique_ptr<Deprojector> makeDeprojector(bool prefer_gpu = true);

}  // namespace tauv_vision
