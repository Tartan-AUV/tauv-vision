/// @file
/// vision_common: masks rgb pixels whose odom-frame point is above the water surface.
/// Parameters and topics are documented in README.md.

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/exceptions.h>
#include <tf2/time.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/buffer_interface.h>
#include <tf2_ros/transform_listener.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "tauv_vision/vision_common/deprojection.hpp"

namespace tauv_vision {

namespace enc = sensor_msgs::image_encodings;
using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;

namespace {

/// @return True if this host stores integers big-endian.
bool hostIsBigEndian() {
    const uint16_t probe = 1;
    uint8_t first;
    std::memcpy(&first, &probe, 1);
    return first == 0;
}

/**
 * @brief Maps a depth image's encoding to the backend's format.
 *
 * Values are used as-is, in millimetres; 0 means no depth.
 * @param[in] msg     Depth image.
 * @param[out] format Set on success.
 * @param[out] error  Set on failure.
 * @return False for an unsupported encoding or byte order.
 */
bool depthFormatFor(const Image& msg, DepthFormat& format, std::string& error) {
    if (msg.is_bigendian != hostIsBigEndian()) {
        error = "depth image byte order does not match host";
        return false;
    }
    if (msg.encoding == enc::TYPE_16UC1 || msg.encoding == enc::MONO16) {
        format = DepthFormat::kU16;
    } else if (msg.encoding == enc::TYPE_16SC1) {
        format = DepthFormat::kS16;
    } else if (msg.encoding == enc::TYPE_32FC1) {
        format = DepthFormat::kF32;
    } else {
        error = "unsupported depth encoding '" + msg.encoding + "'";
        return false;
    }
    return true;
}

/**
 * @brief Parses a keep_connected_to_edge parameter value.
 * @param[in] name  One of top/bottom/left/right/none.
 * @param[out] edge Set on success.
 * @return False if name is not a valid edge.
 */
bool parseKeepEdge(const std::string& name, KeepEdge& edge) {
    static const std::pair<const char*, KeepEdge> kNames[] = {{"none", KeepEdge::kNone},
                                                              {"top", KeepEdge::kTop},
                                                              {"bottom", KeepEdge::kBottom},
                                                              {"left", KeepEdge::kLeft},
                                                              {"right", KeepEdge::kRight}};
    for (const auto& [n, e] : kNames) {
        if (name == n) {
            edge = e;
            return true;
        }
    }
    return false;
}

/**
 * @brief Converts a TF transform to the backend's 3x4 matrix.
 * @param[in] tf Transform.
 * @return Row-major rotation and translation.
 */
Transform3x4 toTransform3x4(const geometry_msgs::msg::TransformStamped& tf) {
    const auto& q = tf.transform.rotation;
    const auto& t = tf.transform.translation;
    const tf2::Matrix3x3 r(tf2::Quaternion(q.x, q.y, q.z, q.w));
    const double trans[3] = {t.x, t.y, t.z};

    Transform3x4 out{};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            out.m[row * 4 + col] = static_cast<float>(r[row][col]);
        }
        out.m[row * 4 + 3] = static_cast<float>(trans[row]);
    }
    return out;
}

}  // namespace

/// @brief Node that publishes the rgb image with pixels above the water surface removed.
class VisionCommon : public rclcpp::Node {
   public:
    /**
     * @brief Declares parameters, picks the backend and sets up TF, subscriptions and publishers.
     * @param[in] options Node options.
     * @throws std::invalid_argument if keep_connected_to_edge is invalid.
     */
    explicit VisionCommon(const rclcpp::NodeOptions& options) : Node("vision_common", options) {
        const auto rgb_topic = declare_parameter<std::string>("rgb_topic", "oak/rgb/image_raw");

        const auto depth_topic = declare_parameter<std::string>("depth_topic", "oak/stereo/image_raw");
        const auto info_topic = declare_parameter<std::string>("camera_info_topic", "oak/rgb/camera_info");
        odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
        
        declare_parameter<std::string>("robot_frame", "os/base_link");
        
        // Parameters are documented in README.md.
        surface_height_ = declare_parameter<double>("surface_height", -0.05);
        close_kernel_size_ = static_cast<int>(declare_parameter<int64_t>("close_kernel_size", 5));
        {
            const auto name = declare_parameter<std::string>("keep_connected_to_edge", "top");
            KeepEdge edge;
            if (!parseKeepEdge(name, edge)) {
                throw std::invalid_argument("keep_connected_to_edge must be one of "
                                            "top/bottom/left/right/none, got '" +
                                            name + "'");
            }
            keep_edge_ = edge;
        }
        const double tf_timeout = declare_parameter<double>("tf_timeout", 0.2);

        debug_mode_ = declare_parameter<bool>("debug_mode", true);
        const bool use_gpu = declare_parameter<bool>("use_gpu", true);

        tf_timeout_ = tf2::durationFromSec(tf_timeout);

        deprojector_ = makeDeprojector(use_gpu);
        RCLCPP_INFO(get_logger(), "Deprojection backend: %s", deprojector_->name().c_str());

        // Own thread, so the blocking lookup doesn't starve TF updates.
        tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

        const auto sensor_qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();

        // Depth is aligned to rgb, stamped <1 ms apart. Best-effort drops most
        // large frames (2.3 of 10 Hz measured), but can't receive from a
        // best-effort publisher, hence the switch.
        const auto input_qos = declare_parameter<bool>("reliable_inputs", true)
                                   ? rmw_qos_profile_default
                                   : rmw_qos_profile_sensor_data;
        rgb_sub_.subscribe(this, rgb_topic, input_qos);
        depth_sub_.subscribe(this, depth_topic, input_qos);
        sync_ = std::make_unique<Sync>(SyncPolicy(10), rgb_sub_, depth_sub_);
        sync_->getPolicy()->setMaxIntervalDuration(rclcpp::Duration::from_seconds(0.02));
        // Humble's message_filters can't bind lambdas, hence the member function.
        sync_->registerCallback(&VisionCommon::onSyncedFrames, this);
        
        info_sub_ = create_subscription<CameraInfo>(info_topic,
                                                    sensor_qos,
                                                    [this](CameraInfo::ConstSharedPtr msg) {
                                                        camera_info_ = msg;
                                                    });

        // Reliable: best-effort loses most ~768 KB frames to DDS fragmentation.
        const auto output_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable();
        crop_pub_ = create_publisher<Image>("/vision/common/surface_crop", output_qos);
        mask_pub_ = create_publisher<Image>("/vision/common/surface_crop_mask", output_qos);

        param_cb_ = add_on_set_parameters_callback([this](const std::vector<rclcpp::Parameter>& ps) {
            for (const auto& p : ps) {
                if (p.get_name() == "surface_height") {
                    surface_height_ = p.as_double();
                } else if (p.get_name() == "close_kernel_size") {
                    close_kernel_size_ = static_cast<int>(p.as_int());
                } else if (p.get_name() == "keep_connected_to_edge") {
                    KeepEdge edge;
                    if (!parseKeepEdge(p.as_string(), edge)) {
                        rcl_interfaces::msg::SetParametersResult result;
                        result.successful = false;
                        result.reason = "must be one of top/bottom/left/right/none";
                        return result;
                    }
                    keep_edge_ = edge;
                }
            }
            rcl_interfaces::msg::SetParametersResult result;
            result.successful = true;
            return result;
        });

        if (debug_mode_) {
            for (const char* topic : {"debug_xyz", "debug_odom_xyz"}) {
                debug_pubs_[topic] = create_publisher<Image>(topic, sensor_qos);
            }
        }

        RCLCPP_INFO(get_logger(), "vision_common node ready.");
    }

   private:
    /**
     * @brief message_filters callback for a time-matched rgb and depth pair.
     * @param[in] rgb   Rgb image.
     * @param[in] depth Depth image aligned to rgb.
     */
    void onSyncedFrames(const Image::ConstSharedPtr& rgb, const Image::ConstSharedPtr& depth) {
        onFrames(*rgb, *depth);
    }

    /**
     * @brief Processes one frame and logs throughput every 10 s.
     * @param[in] rgb   Rgb image.
     * @param[in] depth Depth image; skipped if its size differs from rgb.
     */
    void onFrames(const Image& rgb, const Image& depth) {
        const auto start = std::chrono::steady_clock::now();
        if (rgb.width != depth.width || rgb.height != depth.height) {
            RCLCPP_WARN_THROTTLE(get_logger(),
                                 *get_clock(),
                                 2000,
                                 "rgb (%ux%u) and depth (%ux%u) sizes differ; is depth aligned "
                                 "to rgb? Skipping frame.",
                                 rgb.width,
                                 rgb.height,
                                 depth.width,
                                 depth.height);
            return;
        }
        if (deprojectToOdom(depth)) {
            publishSurfaceCrop(rgb);
        }
        const auto end = std::chrono::steady_clock::now();

        // Wall time, so it reads the same under sim time.
        ++stats_frames_;
        stats_busy_ += end - start;
        const std::chrono::duration<double> window = end - stats_window_start_;
        if (window.count() >= 10.0) {
            RCLCPP_INFO(get_logger(),
                        "%.1f frames/s, %.2f ms mean callback",
                        stats_frames_ / window.count(),
                        std::chrono::duration<double, std::milli>(stats_busy_).count() /
                            stats_frames_);
            stats_frames_ = 0;
            stats_busy_ = {};
            stats_window_start_ = end;
        }
    }

    /**
     * @brief Deprojects a depth image into the odom frame, using TF at the image stamp.
     *
     * Also publishes the debug point images when debug_mode is set.
     * @param[in] msg Depth image.
     * @return False if the frame was skipped (no camera_info, bad encoding or no TF);
     *         otherwise the deprojector holds the odom-frame points.
     */
    bool deprojectToOdom(const Image& msg) {
        if (!camera_info_) {
            RCLCPP_WARN_THROTTLE(get_logger(),
                                 *get_clock(),
                                 2000,
                                 "No camera_info yet; skipping frame.");
            return false;
        }

        std::string error;
        DepthFormat format;
        if (!depthFormatFor(msg, format, error)) {
            RCLCPP_WARN_THROTTLE(get_logger(),
                                 *get_clock(),
                                 2000,
                                 "%s; skipping frame.",
                                 error.c_str());
            return false;
        }

        const auto& k = camera_info_->k;
        const Intrinsics intrinsics{static_cast<float>(k[0]),
                                    static_cast<float>(k[4]),
                                    static_cast<float>(k[2]),
                                    static_cast<float>(k[5])};
        deprojector_->setDepth(msg.data.data(), format, msg.width, msg.height, msg.step);

        // Before the TF lookup, so a TF dropout doesn't hide it.
        if (debug_mode_) {
            deprojector_->deprojectToCameraMm(intrinsics);
            publishNormalized(msg, "debug_xyz", -5000.0f, 5000.0f);
        }

        geometry_msgs::msg::TransformStamped cam_to_odom;
        try {
            // At the image stamp, not latest, so lag doesn't misplace points.
            cam_to_odom = tf_buffer_->lookupTransform(odom_frame_,
                                                      msg.header.frame_id,
                                                      tf2_ros::fromMsg(msg.header.stamp),
                                                      tf_timeout_);
        } catch (const tf2::TransformException& e) {
            RCLCPP_WARN_THROTTLE(get_logger(),
                                 *get_clock(),
                                 2000,
                                 "TF unavailable (%s); skipping frame.",
                                 e.what());
            return false;
        }

        deprojector_->deprojectToFrame(intrinsics, toTransform3x4(cam_to_odom));

        if (debug_mode_) {
            publishNormalized(msg, "debug_odom_xyz", -1.0f, 1.0f);
        }
        return true;
    }

    /**
     * @brief Builds the keep mask and publishes surface_crop_mask and surface_crop.
     *
     * Does nothing if neither topic has subscribers.
     * @param[in] rgb Rgb image matching the deprojected depth.
     */
    void publishSurfaceCrop(const Image& rgb) {
        const bool want_mask = hasSubscribers(mask_pub_);
        const bool want_crop = hasSubscribers(crop_pub_);
        if (!want_mask && !want_crop) {
            return;
        }

        KeepMaskOptions options;
        options.max_z = static_cast<float>(surface_height_);
        options.close_size = close_kernel_size_;
        options.edge = keep_edge_;
        deprojector_->buildKeepMask(options);

        if (want_mask) {
            auto mask = std::make_unique<Image>();
            mask->header = rgb.header;
            mask->height = rgb.height;
            mask->width = rgb.width;
            mask->encoding = enc::MONO8;
            mask->is_bigendian = false;
            mask->step = rgb.width;
            mask->data.resize(static_cast<size_t>(mask->step) * mask->height);
            deprojector_->downloadMask(mask->data.data());
            mask_pub_->publish(std::move(mask));
        }

        if (want_crop) {
            auto out = std::make_unique<Image>();
            out->header = rgb.header;
            out->height = rgb.height;
            out->width = rgb.width;
            out->encoding = rgb.encoding;
            out->is_bigendian = rgb.is_bigendian;
            out->step = rgb.step;
            out->data.resize(rgb.data.size());
            const int bytes_per_pixel =
                enc::numChannels(rgb.encoding) * enc::bitDepth(rgb.encoding) / 8;
            deprojector_->applyMask(rgb.data.data(), rgb.step, bytes_per_pixel, out->data.data());
            crop_pub_->publish(std::move(out));
        }
    }

    /**
     * @brief Whether a publisher has any inter- or intra-process subscribers.
     * @param[in] pub Publisher.
     * @return True if anyone is subscribed.
     */
    template <typename PublisherT>
    static bool hasSubscribers(const PublisherT& pub) {
        return pub->get_subscription_count() > 0 || pub->get_intra_process_subscription_count() > 0;
    }

    /**
     * @brief Publishes the current points as rgb8, if the topic has subscribers.
     * @param[in] source    Image whose header and size to copy.
     * @param[in] topic     Debug topic name.
     * @param[in] min_value Coordinate mapped to 0.
     * @param[in] max_value Coordinate mapped to 255.
     */
    void publishNormalized(const Image& source,
                           const std::string& topic,
                           float min_value,
                           float max_value) {
        const auto it = debug_pubs_.find(topic);
        if (it == debug_pubs_.end() || !hasSubscribers(it->second)) {
            return;
        }

        auto out = std::make_unique<Image>();
        out->header = source.header;
        out->height = source.height;
        out->width = source.width;
        out->encoding = enc::RGB8;
        out->is_bigendian = false;
        out->step = source.width * 3;
        out->data.resize(static_cast<size_t>(out->step) * out->height);
        deprojector_->normalizePoints(min_value, max_value, out->data.data());

        it->second->publish(std::move(out));
    }

    std::string odom_frame_;
    bool debug_mode_ = true;
    std::atomic<double> surface_height_{-0.05};
    std::atomic<int> close_kernel_size_{5};
    std::atomic<KeepEdge> keep_edge_{KeepEdge::kTop};
    tf2::Duration tf_timeout_{};

    std::unique_ptr<Deprojector> deprojector_;
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

    using SyncPolicy = message_filters::sync_policies::ApproximateTime<Image, Image>;
    using Sync = message_filters::Synchronizer<SyncPolicy>;
    message_filters::Subscriber<Image> rgb_sub_;
    message_filters::Subscriber<Image> depth_sub_;
    std::unique_ptr<Sync> sync_;
    rclcpp::Subscription<CameraInfo>::SharedPtr info_sub_;
    std::unordered_map<std::string, rclcpp::Publisher<Image>::SharedPtr> debug_pubs_;
    rclcpp::Publisher<Image>::SharedPtr crop_pub_;
    rclcpp::Publisher<Image>::SharedPtr mask_pub_;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_;

    CameraInfo::ConstSharedPtr camera_info_;

    int stats_frames_ = 0;
    std::chrono::steady_clock::duration stats_busy_{};
    std::chrono::steady_clock::time_point stats_window_start_ = std::chrono::steady_clock::now();
};

}  // namespace tauv_vision

RCLCPP_COMPONENTS_REGISTER_NODE(tauv_vision::VisionCommon)
