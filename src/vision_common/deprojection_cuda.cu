/// @file
/// CUDA backend. All per-pixel work runs as kernels; data stays on the GPU unless downloaded.

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "deprojection_math.hpp"
#include "tauv_vision/vision_common/deprojection.hpp"

namespace tauv_vision {

namespace {

/**
 * @brief Throws on a CUDA error.
 * @param[in] err  Result of a CUDA call.
 * @param[in] what Operation name for the message.
 * @throws std::runtime_error if err is not cudaSuccess.
 */
void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

/// Thread block for the per-pixel 2D kernels.
const dim3 kBlock(32, 8);

/**
 * @brief Converts raw depth to float millimetres, one thread per pixel.
 * @param[in] raw           Raw depth image.
 * @param[in] format        Pixel format.
 * @param[in] step          Row stride in bytes.
 * @param[in] width, height Image size.
 * @param[out] depth_mm     Output, width * height floats.
 */
__global__ void depthToMmKernel(
    const uint8_t* raw, DepthFormat format, size_t step, int width, int height, float* depth_mm) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;
    if (u < width && v < height) {
        depth_mm[v * width + u] = detail::readDepthMm(raw, format, step, u, v);
    }
}

/**
 * @brief Deprojects to camera-frame millimetres, one thread per pixel.
 * @param[in] depth_mm      Depth in millimetres.
 * @param[in] width, height Image size.
 * @param[in] k             Intrinsics.
 * @param[out] xyz          Output, width * height * 3 floats.
 */
__global__ void deprojectToCameraMmKernel(const float* depth_mm, int width, int height, Intrinsics k, float* xyz) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;
    if (u < width && v < height) {
        const int i = v * width + u;
        detail::deprojectPixel(depth_mm[i], u, v, k, xyz + 3 * i);
    }
}

/**
 * @brief Deprojects to metres in a target frame, one thread per pixel.
 * @param[in] depth_mm      Depth in millimetres; 0 gives NaN.
 * @param[in] width, height Image size.
 * @param[in] k             Intrinsics.
 * @param[in] t             Camera-to-target transform.
 * @param[out] xyz          Output, width * height * 3 floats.
 */
__global__ void deprojectToFrameKernel(const float* depth_mm, int width, int height, Intrinsics k, Transform3x4 t, float* xyz) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;
    if (u < width && v < height) {
        const int i = v * width + u;
        detail::deprojectPixelToFrame(depth_mm[i], u, v, k, t, xyz + 3 * i);
    }
}

/**
 * @brief Maps each coordinate to 0..255, one thread per coordinate.
 * @param[in] xyz       Points.
 * @param[in] n         Number of coordinates (3 per pixel).
 * @param[in] min_value Coordinate mapped to 0.
 * @param[in] scale     255 / (max_value - min_value).
 * @param[out] out      Output, n bytes.
 */
__global__ void normalizeKernel(const float* xyz, int n, float min_value, float scale, uint8_t* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = detail::normalizeChannel(xyz[i], min_value, scale);
    }
}

/**
 * @brief Thresholds point z into the keep mask, one thread per pixel.
 * @param[in] xyz   Points.
 * @param[in] n     Number of pixels.
 * @param[in] max_z Highest kept z.
 * @param[out] mask Output, n bytes.
 */
__global__ void keepMaskKernel(const float* xyz, int n, float max_z, uint8_t* mask) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        mask[i] = detail::keepValue(xyz[3 * i + 2], max_z);
    }
}

/**
 * @brief One separable dilate or erode pass, one thread per pixel.
 * @param[in] src           Input mask.
 * @param[in] width, height Mask size.
 * @param[in] radius        Half window size.
 * @param[in] horizontal    Along rows if true, else along columns.
 * @param[in] dilate        Dilate if true, else erode.
 * @param[out] dst          Output mask; must not alias src.
 */
__global__ void morphKernel(const uint8_t* src,
                            int width,
                            int height,
                            int radius,
                            bool horizontal,
                            bool dilate,
                            uint8_t* dst) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;
    if (u < width && v < height) {
        dst[v * width + u] = detail::morphAt(src, width, height, u, v, radius, horizontal, dilate);
    }
}

/**
 * @brief Copies image pixels the mask keeps and zeroes the rest, one thread per pixel.
 * @param[in] image           Input image.
 * @param[in] step            Row stride of image and out, in bytes.
 * @param[in] bytes_per_pixel Pixel size in bytes.
 * @param[in] width, height   Image size.
 * @param[in] mask            Keep mask.
 * @param[out] out            Output image; row padding is not written.
 */
__global__ void applyMaskKernel(const uint8_t* image,
                                size_t step,
                                int bytes_per_pixel,
                                int width,
                                int height,
                                const uint8_t* mask,
                                uint8_t* out) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;
    if (u < width && v < height) {
        const size_t offset = static_cast<size_t>(v) * step + u * bytes_per_pixel;
        detail::applyMaskPixel(image + offset, out + offset, bytes_per_pixel, mask[v * width + u]);
    }
}

/**
 * @brief Seeds the connectivity fill with the kept pixels on an edge, one thread per pixel.
 * @param[in] mask          Keep mask.
 * @param[in] width, height Mask size.
 * @param[in] edge          Seed edge.
 * @param[out] reach        Output, 1 where reached.
 */
__global__ void seedReachKernel(
    const uint8_t* mask, int width, int height, KeepEdge edge, uint8_t* reach) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;
    if (u < width && v < height) {
        const int i = v * width + u;
        reach[i] = mask[i] && detail::onEdge(u, v, width, height, edge);
    }
}

/**
 * @brief One connectivity sweep: each thread carries reach along one row or column, both ways.
 *
 * The host repeats row and column sweeps until nothing changes.
 * @param[in] mask          Keep mask; removed pixels block the fill.
 * @param[in] width, height Mask size.
 * @param[in] along_rows    One thread per row if true, else per column.
 * @param[in,out] reach     Fill state, updated in place.
 * @param[out] changed      Set to 1 if any pixel was newly reached.
 */
__global__ void sweepKernel(const uint8_t* mask,
                            int width,
                            int height,
                            bool along_rows,
                            uint8_t* reach,
                            int* changed) {
    const int line = blockIdx.x * blockDim.x + threadIdx.x;
    const int lines = along_rows ? height : width;
    if (line >= lines) {
        return;
    }
    const int length = along_rows ? width : height;
    const int start = along_rows ? line * width : line;
    const int stride = along_rows ? 1 : width;

    bool any = false;
    for (int dir = 0; dir < 2; ++dir) {
        uint8_t carry = 0;
        for (int k = 0; k < length; ++k) {
            const int idx = start + (dir == 0 ? k : length - 1 - k) * stride;
            if (!mask[idx]) {
                carry = 0;
            } else if (reach[idx]) {
                carry = 1;
            } else if (carry) {
                reach[idx] = 1;
                any = true;
            }
        }
    }
    if (any) {
        *changed = 1;
    }
}

/**
 * @brief Keeps only the reached pixels, one thread per pixel.
 * @param[in,out] mask Keep mask, updated in place.
 * @param[in] reach    Fill result.
 * @param[in] n        Number of pixels.
 */
__global__ void applyReachKernel(uint8_t* mask, const uint8_t* reach, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        mask[i] = reach[i] ? detail::kKeep : detail::kRemove;
    }
}

/// @brief A device buffer that only grows, so steady image sizes allocate once.
class DeviceBuffer {
   public:
    /// @brief Frees the device allocation.
    ~DeviceBuffer() { cudaFree(ptr_); }

    /**
     * @brief Returns the buffer, growing it if needed (the old contents are lost then).
     * @param[in] bytes  Minimum size.
     * @param[in] stream Stream to synchronize before freeing the old allocation.
     * @return Device pointer.
     */
    template <typename T>
    T* get(size_t bytes, cudaStream_t stream) {
        if (bytes > capacity_) {
            // Earlier work on the stream may still be using the old allocation.
            check(cudaStreamSynchronize(stream), "sync before realloc");
            cudaFree(ptr_);
            ptr_ = nullptr;
            capacity_ = 0;
            check(cudaMalloc(&ptr_, bytes), "cudaMalloc");
            capacity_ = bytes;
        }
        return static_cast<T*>(ptr_);
    }

   private:
    void* ptr_ = nullptr;
    size_t capacity_ = 0;
};

/// @brief Deprojector that runs on the current CUDA device. Overrides are documented on Deprojector.
class CudaDeprojector : public Deprojector {
   public:
    /// @brief Creates a stream on the current device.
    /// @throws std::runtime_error on CUDA errors.
    CudaDeprojector() {
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
        device_name_ = prop.name;
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
    }

    /// @brief Frees device and pinned buffers and destroys the stream.
    ~CudaDeprojector() override {
        cudaFree(d_changed_);
        cudaFreeHost(h_changed_);
        cudaStreamDestroy(stream_);
    }

    /// @brief Not copyable: owns a stream and device buffers.
    CudaDeprojector(const CudaDeprojector&) = delete;
    CudaDeprojector& operator=(const CudaDeprojector&) = delete;

    std::string name() const override { return "cuda (" + device_name_ + ")"; }

    void setDepth(
        const void* data, DepthFormat format, int width, int height, size_t step) override {
        width_ = width;
        height_ = height;
        const size_t raw_bytes = step * height;
        auto* d_raw = raw_.get<uint8_t>(raw_bytes, stream_);
        auto* d_depth = depth_.get<float>(pixels() * sizeof(float), stream_);
        xyz_.get<float>(3 * pixels() * sizeof(float), stream_);
        check(cudaMemcpyAsync(d_raw, data, raw_bytes, cudaMemcpyHostToDevice, stream_),
              "upload depth");
        depthToMmKernel<<<grid(), kBlock, 0, stream_>>>(d_raw, format, step, width_, height_, d_depth);
        check(cudaGetLastError(), "depthToMmKernel");
    }

    void deprojectToCameraMm(const Intrinsics& k) override {
        deprojectToCameraMmKernel<<<grid(), kBlock, 0, stream_>>>(
            depthPtr(), width_, height_, k, xyzPtr());
        check(cudaGetLastError(), "deprojectToCameraMmKernel");
    }

    void deprojectToFrame(const Intrinsics& k, const Transform3x4& cam_to_target) override {
        deprojectToFrameKernel<<<grid(), kBlock, 0, stream_>>>(
            depthPtr(), width_, height_, k, cam_to_target, xyzPtr());
        check(cudaGetLastError(), "deprojectToFrameKernel");
    }

    void downloadPoints(float* xyz_out) override {
        download(xyz_out, xyzPtr(), 3 * pixels() * sizeof(float));
    }

    void normalizePoints(float min_value, float max_value, uint8_t* rgb8_out) override {
        const int n = static_cast<int>(3 * pixels());
        auto* d_out = image_out_.get<uint8_t>(n, stream_);
        normalizeKernel<<<(n + 255) / 256, 256, 0, stream_>>>(
            xyzPtr(), n, min_value, 255.0f / (max_value - min_value), d_out);
        check(cudaGetLastError(), "normalizeKernel");
        download(rgb8_out, d_out, n);
    }

    void buildKeepMask(const KeepMaskOptions& options) override {
        const int n = static_cast<int>(pixels());
        auto* d_mask = maskPtr();
        keepMaskKernel<<<(n + 255) / 256, 256, 0, stream_>>>(xyzPtr(), n, options.max_z, d_mask);
        check(cudaGetLastError(), "keepMaskKernel");

        auto* d_tmp = mask_tmp_.get<uint8_t>(pixels(), stream_);
        const int radius = options.close_size / 2;
        if (radius >= 1) {
            // Closing = dilate then erode, each as a row pass then a column pass,
            // ping-ponging between the mask and a scratch buffer.
            for (const bool dilate : {true, false}) {
                morphKernel<<<grid(), kBlock, 0, stream_>>>(
                    d_mask, width_, height_, radius, true, dilate, d_tmp);
                morphKernel<<<grid(), kBlock, 0, stream_>>>(
                    d_tmp, width_, height_, radius, false, dilate, d_mask);
            }
            check(cudaGetLastError(), "morphKernel");
        }

        if (options.edge != KeepEdge::kNone) {
            keepConnectedTo(options.edge, d_mask, d_tmp);
        }
    }

    void downloadMask(uint8_t* mask_out) override { download(mask_out, maskPtr(), pixels()); }

    void applyMask(const uint8_t* image, size_t step, int bytes_per_pixel, uint8_t* out) override {
        const size_t bytes = step * height_;
        auto* d_in = image_in_.get<uint8_t>(bytes, stream_);
        auto* d_out = image_out_.get<uint8_t>(bytes, stream_);
        check(cudaMemcpyAsync(d_in, image, bytes, cudaMemcpyHostToDevice, stream_), "upload image");
        if (step != static_cast<size_t>(width_) * bytes_per_pixel) {
            // The kernel only writes pixels; don't hand back stale device memory as padding.
            check(cudaMemsetAsync(d_out, 0, bytes, stream_), "zero padding");
        }
        applyMaskKernel<<<grid(), kBlock, 0, stream_>>>(
            d_in, step, bytes_per_pixel, width_, height_, maskPtr(), d_out);
        check(cudaGetLastError(), "applyMaskKernel");
        download(out, d_out, bytes);
    }

   private:
    /**
     * @brief Keeps only the kept pixels 4-connected to an edge (iterated sweeps).
     * @param[in] edge       Seed edge; must not be kNone.
     * @param[in,out] d_mask Device keep mask, updated in place.
     * @param[out] d_reach   Device scratch, width * height bytes.
     */
    void keepConnectedTo(KeepEdge edge, uint8_t* d_mask, uint8_t* d_reach) {
        if (!d_changed_) {
            check(cudaMalloc(&d_changed_, sizeof(int)), "cudaMalloc changed");
            check(cudaMallocHost(&h_changed_, sizeof(int)), "cudaMallocHost changed");
        }
        seedReachKernel<<<grid(), kBlock, 0, stream_>>>(d_mask, width_, height_, edge, d_reach);
        // Real masks settle in a few passes; the cap guards against mazes.
        const int max_passes = width_ + height_;
        for (int pass = 0; pass < max_passes; ++pass) {
            check(cudaMemsetAsync(d_changed_, 0, sizeof(int), stream_), "reset changed");
            sweepKernel<<<(height_ + 127) / 128, 128, 0, stream_>>>(
                d_mask, width_, height_, true, d_reach, d_changed_);
            sweepKernel<<<(width_ + 127) / 128, 128, 0, stream_>>>(
                d_mask, width_, height_, false, d_reach, d_changed_);
            check(cudaGetLastError(), "sweepKernel");
            check(cudaMemcpyAsync(
                      h_changed_, d_changed_, sizeof(int), cudaMemcpyDeviceToHost, stream_),
                  "read changed");
            check(cudaStreamSynchronize(stream_), "sync changed");
            if (!*h_changed_) {
                break;
            }
        }
        const int n = static_cast<int>(pixels());
        applyReachKernel<<<(n + 255) / 256, 256, 0, stream_>>>(d_mask, d_reach, n);
        check(cudaGetLastError(), "applyReachKernel");
    }

    /// @return width * height.
    size_t pixels() const { return static_cast<size_t>(width_) * height_; }
    /// @return Grid covering the image with kBlock.
    dim3 grid() const {
        return dim3((width_ + kBlock.x - 1) / kBlock.x, (height_ + kBlock.y - 1) / kBlock.y);
    }
    /// @return Device depth in millimetres.
    float* depthPtr() { return depth_.get<float>(pixels() * sizeof(float), stream_); }
    /// @return Device points.
    float* xyzPtr() { return xyz_.get<float>(3 * pixels() * sizeof(float), stream_); }
    /// @return Device keep mask.
    uint8_t* maskPtr() { return mask_.get<uint8_t>(pixels(), stream_); }

    /**
     * @brief Copies device memory to the host and waits for it.
     * @param[out] host  Destination.
     * @param[in] device Source.
     * @param[in] bytes  Size.
     */
    void download(void* host, const void* device, size_t bytes) {
        check(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream_), "download");
        check(cudaStreamSynchronize(stream_), "sync");
    }

    std::string device_name_;
    cudaStream_t stream_ = nullptr;
    DeviceBuffer raw_;
    DeviceBuffer depth_;
    DeviceBuffer xyz_;
    DeviceBuffer mask_;
    DeviceBuffer mask_tmp_;
    DeviceBuffer image_in_;
    DeviceBuffer image_out_;
    int* d_changed_ = nullptr;
    int* h_changed_ = nullptr;
    int width_ = 0;
    int height_ = 0;
};

}  // namespace

std::unique_ptr<Deprojector> makeCudaDeprojector() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        cudaGetLastError();  // clear the sticky error so later CUDA calls are not poisoned
        return nullptr;
    }
    return std::make_unique<CudaDeprojector>();
}

}  // namespace tauv_vision
