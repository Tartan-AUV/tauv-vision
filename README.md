# tauv_vision

Vision stack for Tartan AUV: one `ament_cmake` package with C++/CUDA and Python nodes.

```
include/tauv_vision/      public C++ headers
src/<node>/               C++ (.cpp) and CUDA (.cu) sources, one directory per node
tauv_vision/              Python package (rclpy nodes)
test/                     gtests
launch/ config/ configs/  installed to share/tauv_vision
```

## Nodes

| Executable            | Lang     |
|-----------------------|----------|
| `vision_common_node`  | C++/CUDA |
| `bounds_localization` | Python   |
| `cloud_crop_box`      | Python   |
| `bannerTask`          | Python   |

### vision_common

Replaces `warp_publisher`; also the component `tauv_vision::VisionCommon`. Needs depth aligned
to rgb. Per frame, on the GPU (CPU fallback):

1. Deproject depth to odom-frame XYZ; keep pixels with z ≤ `surface_height` (no-depth pixels are kept).
2. Morphologically close the mask.
3. Keep only regions connected to `keep_connected_to_edge`.

`surface_height`, `close_kernel_size` and `keep_connected_to_edge` can be changed live.

| Parameter | Default | |
|---|---|---|
| `surface_height` | -0.05 | odom-frame z of the surface (m) |
| `close_kernel_size` | 5 | closing square side; ≤ 1 disables |
| `keep_connected_to_edge` | `top` | raw image edge: top/bottom/left/right/none. Raw top is the displayed bottom (the OAK is upside down) |
| `rgb_topic`, `depth_topic`, `camera_info_topic` | `oak/rgb/image_raw`, `oak/stereo/image_raw`, `oak/rgb/camera_info` | inputs |
| `odom_frame`, `tf_timeout` | `odom`, 0.2 | TF lookup at the image stamp |
| `debug_mode` | true | publish the debug topics |
| `use_gpu` | true | false forces the CPU backend |
| `reliable_inputs` | true | false if the camera publishes best-effort |

| Topic | Type | |
|---|---|---|
| `/vision/common/surface_crop` | Image | rgb with removed pixels black |
| `/vision/common/surface_crop_mask` | Image mono8 | 255 = kept |
| `debug_xyz`, `debug_odom_xyz` | Image | debug: normalized XYZ |

It logs throughput every 10 s.

## Adding a node

- **Python:** add a module with `main()` to `tauv_vision/` and a line to `CMakeLists.txt`:
  `tauv_vision_add_python_node(my_node tauv_vision.my_node)`
- **C++:** sources in `src/my_node/`, then a library and `rclcpp_components_register_node(...)`
  like `vision_common`. Add `.cu` files only under `TAUV_VISION_HAS_CUDA` and give them a CPU
  fallback.

## CUDA

Kernels build when `nvcc` is found (PATH or `/usr/local/cuda/bin`); otherwise the package
builds CPU-only. Options: `-DTAUV_VISION_ENABLE_CUDA=OFF`, `-DCMAKE_CUDA_ARCHITECTURES=...`
(default `87` on aarch64, `75-real;86-real;89` on x86).

- **Desktop:** the image ships CUDA 12.6. Start with GPU access:
  `docker compose -f docker-compose.yaml -f docker-compose.gpu.yaml up -d --force-recreate tauv-desktop`
- **Orin:** CUDA comes from JetPack.

## Tests

```bash
colcon build --packages-select tauv_vision
colcon test --packages-select tauv_vision --event-handlers console_direct+
```

CUDA tests are skipped without a GPU.

## Large images over DDS

Fast DDS's default 512 KiB shared-memory segment is smaller than a 640x400 bgr8 image, so frames
fall back to fragmented UDP and arrive in bursts. The desktop container sets
`FASTRTPS_DEFAULT_PROFILES_FILE` to `containers/fastdds_profile.xml` (4 MiB segments); do the
same elsewhere.
