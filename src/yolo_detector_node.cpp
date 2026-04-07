#include "qcar2_object_detection/depth_processing.hpp"
#include "qcar2_object_detection/tensorrt_engine.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <cv_bridge/cv_bridge.h>
#include <qcar2_msgs/msg/detection2_d.hpp>
#include <qcar2_msgs/msg/detection2_d_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <std_msgs/msg/header.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{

using qcar2_object_detection::Detection;
using qcar2_object_detection::TensorRTEngine;

struct Rgba
{
  float r;
  float g;
  float b;
  float a;
};

const std::unordered_map<std::string, Rgba> kClassColors = {
  {"stop", {1.0F, 0.0F, 0.0F, 0.9F}},
  {"stop_sign", {1.0F, 0.0F, 0.0F, 0.9F}},
  {"yield", {1.0F, 1.0F, 0.0F, 0.9F}},
  {"red", {1.0F, 0.0F, 0.0F, 0.9F}},
  {"yellow", {1.0F, 1.0F, 0.0F, 0.9F}},
  {"green", {0.0F, 1.0F, 0.0F, 0.9F}},
  {"traffic light", {0.2F, 0.8F, 0.2F, 0.9F}},
  {"person", {0.0F, 0.5F, 1.0F, 0.9F}},
  {"speed_limit", {0.0F, 0.0F, 1.0F, 0.9F}},
};

const Rgba kDefaultColor{0.8F, 0.4F, 0.0F, 0.9F};

std::string normalize_label(const std::string & label)
{
  std::string out;
  out.reserve(label.size());
  bool prev_space = false;
  for (char ch : label) {
    char mapped = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (mapped == '_' || mapped == '-') {
      mapped = ' ';
    }
    if (mapped == ' ') {
      if (!prev_space) {
        out.push_back(mapped);
      }
      prev_space = true;
    } else {
      out.push_back(mapped);
      prev_space = false;
    }
  }
  if (!out.empty() && out.back() == ' ') {
    out.pop_back();
  }
  return out;
}

bool is_traffic_light_class(const std::string & class_name)
{
  const std::string normalized = normalize_label(class_name);
  std::string compact = normalized;
  compact.erase(std::remove(compact.begin(), compact.end(), ' '), compact.end());

  const std::array<std::string, 4> color_only = {"red", "yellow", "green", "greed"};
  if (std::find(color_only.begin(), color_only.end(), normalized) != color_only.end()) {
    return true;
  }
  if (std::find(color_only.begin(), color_only.end(), compact) != color_only.end()) {
    return true;
  }
  if (compact.find("trafficlight") != std::string::npos) {
    return true;
  }
  if (
    normalized.find("traffic") != std::string::npos &&
    (normalized.find("light") != std::string::npos ||
    normalized.find("signal") != std::string::npos))
  {
    return true;
  }
  const bool has_color =
    normalized.find("red") != std::string::npos ||
    normalized.find("yellow") != std::string::npos ||
    normalized.find("green") != std::string::npos;
  return has_color && (
    normalized.find("light") != std::string::npos ||
    normalized.find("signal") != std::string::npos);
}

sensor_msgs::msg::PointCloud2 build_pointcloud2(
  const std_msgs::msg::Header & header,
  const std::vector<cv::Point3f> & points)
{
  sensor_msgs::msg::PointCloud2 msg;
  msg.header = header;
  msg.height = 1;
  msg.width = static_cast<std::uint32_t>(points.size());
  msg.is_bigendian = false;
  msg.is_dense = true;
  msg.point_step = 12;
  msg.row_step = msg.point_step * msg.width;
  msg.fields.resize(3);

  msg.fields[0].name = "x";
  msg.fields[0].offset = 0;
  msg.fields[0].datatype = sensor_msgs::msg::PointField::FLOAT32;
  msg.fields[0].count = 1;

  msg.fields[1].name = "y";
  msg.fields[1].offset = 4;
  msg.fields[1].datatype = sensor_msgs::msg::PointField::FLOAT32;
  msg.fields[1].count = 1;

  msg.fields[2].name = "z";
  msg.fields[2].offset = 8;
  msg.fields[2].datatype = sensor_msgs::msg::PointField::FLOAT32;
  msg.fields[2].count = 1;

  msg.data.resize(points.size() * 12U);
  std::uint8_t * data = msg.data.data();
  for (const auto & pt : points) {
    std::memcpy(data + 0, &pt.x, sizeof(float));
    std::memcpy(data + 4, &pt.y, sizeof(float));
    std::memcpy(data + 8, &pt.z, sizeof(float));
    data += 12;
  }
  return msg;
}

cv::Mat build_depth_vis(const cv::Mat & depth_m)
{
  cv::Mat normalized = cv::Mat::zeros(depth_m.size(), CV_8U);
  double min_val = 0.0;
  double max_val = 0.0;
  cv::minMaxLoc(depth_m, &min_val, &max_val, nullptr, nullptr, depth_m > 0.0F);
  if (max_val > min_val) {
    cv::Mat scaled;
    depth_m.convertTo(scaled, CV_8U, 255.0 / (max_val - min_val), -min_val * 255.0 / (max_val - min_val));
    scaled.copyTo(normalized, depth_m > 0.0F);
  }
  cv::Mat colored;
  cv::applyColorMap(normalized, colored, cv::COLORMAP_JET);
  return colored;
}

class YoloDetectorNode : public rclcpp::Node
{
public:
  YoloDetectorNode()
  : Node("yolo_detector")
  {
    declare_parameter<std::string>("engine_path", "best.engine");
    declare_parameter<std::string>("class_names_file", "");
    declare_parameter<std::string>("input_topic", "/camera/color_image");
    declare_parameter<std::string>(
      "aligned_depth_topic", "/camera/aligned_depth_to_color/image_raw");
    declare_parameter<std::string>(
      "camera_info_topic", "/camera/aligned_depth_to_color/camera_info");
    declare_parameter<std::string>("output_topic", "/yolo_detection");
    declare_parameter<std::string>("detections_topic", "/yolo_detections");
    declare_parameter<bool>("publish_annotated_image", false);
    declare_parameter<bool>("publish_depth_result", false);
    declare_parameter<bool>("publish_markers", true);
    declare_parameter<bool>("publish_pointcloud", false);
    declare_parameter<double>("confidence_threshold", 0.5);
    declare_parameter<double>("depth_scale", 1000.0);
    declare_parameter<double>("min_depth_m", 0.1);
    declare_parameter<double>("max_depth_m", 2.0);
    declare_parameter<double>("default_detection_max_depth_m", 1.5);
    declare_parameter<double>("traffic_light_detection_max_depth_m", 2.0);
    declare_parameter<double>("depth_bin_size_m", 0.03);
    declare_parameter<double>("depth_tolerance_m", 0.05);
    declare_parameter<int>("min_cluster_pixels", 10);
    declare_parameter<int>("ransac_iterations", 50);
    declare_parameter<double>("ransac_inlier_threshold_m", 0.05);
    declare_parameter<double>("ransac_min_inlier_ratio", 0.5);

    const auto package_share = std::filesystem::path(
      ament_index_cpp::get_package_share_directory("qcar2_object_detection"));
    std::filesystem::path engine_path = resolve_path(
      get_parameter("engine_path").as_string(), package_share);
    const std::filesystem::path class_names_file = resolve_path(
      get_parameter("class_names_file").as_string(), package_share);

    confidence_threshold_ = static_cast<float>(get_parameter("confidence_threshold").as_double());
    depth_scale_ = static_cast<float>(get_parameter("depth_scale").as_double());
    min_depth_m_ = static_cast<float>(get_parameter("min_depth_m").as_double());
    max_depth_m_ = static_cast<float>(get_parameter("max_depth_m").as_double());
    default_detection_max_depth_m_ = static_cast<float>(
      get_parameter("default_detection_max_depth_m").as_double());
    traffic_light_detection_max_depth_m_ = static_cast<float>(
      get_parameter("traffic_light_detection_max_depth_m").as_double());
    depth_bin_size_m_ = static_cast<float>(get_parameter("depth_bin_size_m").as_double());
    depth_tolerance_m_ = static_cast<float>(get_parameter("depth_tolerance_m").as_double());
    min_cluster_pixels_ = get_parameter("min_cluster_pixels").as_int();
    ransac_iterations_ = get_parameter("ransac_iterations").as_int();
    ransac_inlier_threshold_m_ = static_cast<float>(
      get_parameter("ransac_inlier_threshold_m").as_double());
    ransac_min_inlier_ratio_ = static_cast<float>(
      get_parameter("ransac_min_inlier_ratio").as_double());
    publish_annotated_image_ = get_parameter("publish_annotated_image").as_bool();
    publish_depth_result_ = get_parameter("publish_depth_result").as_bool();
    publish_markers_ = get_parameter("publish_markers").as_bool();
    publish_pointcloud_ = get_parameter("publish_pointcloud").as_bool();
    depth_sampling_max_depth_m_ = std::max(
      max_depth_m_,
      std::max(default_detection_max_depth_m_, traffic_light_detection_max_depth_m_));

    auto class_names = load_class_names(class_names_file);
    engine_ = std::make_unique<TensorRTEngine>(
      engine_path.string(), confidence_threshold_, std::move(class_names));

    const auto input_topic = get_parameter("input_topic").as_string();
    const auto aligned_depth_topic = get_parameter("aligned_depth_topic").as_string();
    const auto camera_info_topic = get_parameter("camera_info_topic").as_string();
    const auto output_topic = get_parameter("output_topic").as_string();
    const auto detections_topic = get_parameter("detections_topic").as_string();

    detections_pub_ = create_publisher<qcar2_msgs::msg::Detection2DArray>(detections_topic, 10);
    if (publish_annotated_image_) {
      annotated_pub_ = create_publisher<sensor_msgs::msg::Image>(output_topic, 10);
    }
    if (publish_depth_result_) {
      depth_result_pub_ = create_publisher<sensor_msgs::msg::Image>("/depth_result", 10);
    }
    if (publish_markers_) {
      marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/yolo_markers", 10);
    }
    if (publish_pointcloud_) {
      pointcloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/yolo_pointcloud", 10);
    }

    color_sub_ = create_subscription<sensor_msgs::msg::Image>(
      input_topic,
      10,
      std::bind(&YoloDetectorNode::color_callback, this, std::placeholders::_1));
    depth_sub_ = create_subscription<sensor_msgs::msg::Image>(
      aligned_depth_topic,
      10,
      std::bind(&YoloDetectorNode::depth_callback, this, std::placeholders::_1));
    camera_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      camera_info_topic,
      10,
      std::bind(&YoloDetectorNode::camera_info_callback, this, std::placeholders::_1));

    RCLCPP_INFO(get_logger(), "Subscribing - color: %s", input_topic.c_str());
    RCLCPP_INFO(get_logger(), "Subscribing - aligned depth: %s", aligned_depth_topic.c_str());
    RCLCPP_INFO(get_logger(), "Subscribing - camera info: %s", camera_info_topic.c_str());
    RCLCPP_INFO(get_logger(), "Publishing detections to: %s", detections_topic.c_str());
  }

private:
  static std::filesystem::path resolve_path(
    const std::string & value,
    const std::filesystem::path & package_share)
  {
    if (value.empty()) {
      return {};
    }
    const std::filesystem::path path(value);
    if (path.is_absolute()) {
      return path;
    }
    return package_share / path;
  }

  static std::vector<std::string> load_class_names(const std::filesystem::path & path)
  {
    std::vector<std::string> names;
    if (path.empty()) {
      return names;
    }
    std::ifstream stream(path);
    std::string line;
    while (std::getline(stream, line)) {
      if (!line.empty()) {
        names.push_back(line);
      }
    }
    return names;
  }

  void camera_info_callback(const sensor_msgs::msg::CameraInfo::SharedPtr msg)
  {
    const auto & k = msg->k;
    if (k[0] <= 0.0 || k[4] <= 0.0) {
      return;
    }
    fx_ = static_cast<float>(k[0]);
    fy_ = static_cast<float>(k[4]);
    cx_ = static_cast<float>(k[2]);
    cy_ = static_cast<float>(k[5]);
    intrinsics_ready_ = true;
  }

  void depth_callback(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    try {
      cv_bridge::CvImageConstPtr cv_ptr = cv_bridge::toCvShare(msg, msg->encoding);
      cv::Mat depth_f32;
      if (cv_ptr->image.type() == CV_16UC1) {
        cv_ptr->image.convertTo(depth_f32, CV_32F, 1.0 / depth_scale_);
      } else if (cv_ptr->image.type() == CV_32FC1) {
        depth_f32 = cv_ptr->image.clone();
      } else {
        return;
      }
      std::lock_guard<std::mutex> lock(depth_mutex_);
      current_depth_m_ = depth_f32;
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_logger(), "Depth conversion failed: %s", e.what());
    }
  }

  void color_callback(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    if (!intrinsics_ready_) {
      return;
    }

    cv_bridge::CvImageConstPtr cv_ptr;
    try {
      cv_ptr = cv_bridge::toCvShare(msg, "bgr8");
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_logger(), "Image conversion failed: %s", e.what());
      return;
    }

    cv::Mat depth_m;
    {
      std::lock_guard<std::mutex> lock(depth_mutex_);
      if (!current_depth_m_.empty()) {
        depth_m = current_depth_m_.clone();
      }
    }

    std::vector<Detection> detections;
    try {
      detections = engine_->infer(cv_ptr->image);
    } catch (const std::exception & e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "TensorRT inference failed: %s", e.what());
      return;
    }

    qcar2_msgs::msg::Detection2DArray det_array;
    det_array.header = msg->header;

    visualization_msgs::msg::MarkerArray markers;
    if (marker_pub_ != nullptr) {
      visualization_msgs::msg::Marker clear;
      clear.action = visualization_msgs::msg::Marker::DELETEALL;
      markers.markers.push_back(clear);
    }

    cv::Mat annotated;
    if (annotated_pub_ != nullptr) {
      annotated = cv_ptr->image.clone();
    }

    std::vector<cv::Point3f> all_inlier_points;
    int marker_id = 0;
    const int img_w = cv_ptr->image.cols;
    const int img_h = cv_ptr->image.rows;

    for (const auto & det : detections) {
      const std::string class_name = engine_->get_class_name(det.class_id);
      const int x0 = std::max(0, static_cast<int>(det.cx - det.w * 0.5F));
      const int y0 = std::max(0, static_cast<int>(det.cy - det.h * 0.5F));
      const int x1 = std::min(img_w, static_cast<int>(det.cx + det.w * 0.5F));
      const int y1 = std::min(img_h, static_cast<int>(det.cy + det.h * 0.5F));
      if (x1 <= x0 || y1 <= y0) {
        continue;
      }

      float depth_val = 0.0F;
      cv::Point3f position(0.0F, 0.0F, 0.0F);
      std::vector<cv::Point3f> inlier_points;

      if (!depth_m.empty()) {
        const cv::Rect bbox(x0, y0, x1 - x0, y1 - y0);
        cv::Mat roi = depth_m(bbox);
        cv::Mat cluster_mask = qcar2_object_detection::histogram_depth_cluster(
          roi, depth_bin_size_m_, min_depth_m_, depth_sampling_max_depth_m_, depth_tolerance_m_);
        const int cluster_pixels = cv::countNonZero(cluster_mask);
        if (cluster_pixels < min_cluster_pixels_) {
          continue;
        }

        std::vector<cv::Point3f> points_3d = qcar2_object_detection::backproject_to_3d(
          depth_m, cluster_mask, bbox, fx_, fy_, cx_, cy_);
        if (points_3d.empty()) {
          continue;
        }

        auto [centroid, inliers] = qcar2_object_detection::ransac_centroid(
          points_3d, ransac_iterations_, ransac_inlier_threshold_m_, ransac_min_inlier_ratio_);
        if (!centroid.has_value()) {
          continue;
        }
        position = centroid.value();
        inlier_points = std::move(inliers);
        depth_val = position.z;
      }

      const float max_allowed = is_traffic_light_class(class_name) ?
        traffic_light_detection_max_depth_m_ : default_detection_max_depth_m_;
      if (depth_val <= 0.0F || depth_val > max_allowed) {
        continue;
      }

      qcar2_msgs::msg::Detection2D out;
      out.class_name = class_name;
      out.class_id = det.class_id;
      out.confidence = det.confidence;
      out.center_x = det.cx;
      out.center_y = det.cy;
      out.width = det.w;
      out.height = det.h;
      out.depth = depth_val;
      out.depth_sample = depth_val;
      out.depth_sample_u = static_cast<int32_t>(det.cx);
      out.depth_sample_v = static_cast<int32_t>(det.cy);
      out.position_x = position.x;
      out.position_y = position.y;
      out.position_z = position.z;
      det_array.detections.push_back(out);

      if (!annotated.empty()) {
        cv::rectangle(annotated, cv::Point(x0, y0), cv::Point(x1, y1), cv::Scalar(0, 255, 0), 2);
        const std::string label = class_name + " " +
          cv::format("%.2f %.2fm", det.confidence, depth_val);
        cv::putText(
          annotated, label, cv::Point(x0, std::max(0, y0 - 5)),
          cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
      }

      if (marker_pub_ != nullptr) {
        const auto it = kClassColors.find(normalize_label(class_name));
        const Rgba rgba = (it != kClassColors.end()) ? it->second : kDefaultColor;

        visualization_msgs::msg::Marker sphere;
        sphere.header = msg->header;
        sphere.ns = "yolo_detections";
        sphere.id = marker_id;
        sphere.type = visualization_msgs::msg::Marker::SPHERE;
        sphere.action = visualization_msgs::msg::Marker::ADD;
        sphere.pose.position.x = position.x;
        sphere.pose.position.y = position.y;
        sphere.pose.position.z = position.z;
        sphere.pose.orientation.w = 1.0;
        sphere.scale.x = 0.05;
        sphere.scale.y = 0.05;
        sphere.scale.z = 0.05;
        sphere.color.r = rgba.r;
        sphere.color.g = rgba.g;
        sphere.color.b = rgba.b;
        sphere.color.a = rgba.a;
        sphere.lifetime = rclcpp::Duration(0, 500000000).to_msg();
        markers.markers.push_back(sphere);

        visualization_msgs::msg::Marker text;
        text.header = msg->header;
        text.ns = "yolo_labels";
        text.id = marker_id;
        text.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        text.action = visualization_msgs::msg::Marker::ADD;
        text.pose.position.x = position.x;
        text.pose.position.y = position.y - 0.06F;
        text.pose.position.z = position.z;
        text.pose.orientation.w = 1.0;
        text.scale.z = 0.04;
        text.color.r = 1.0F;
        text.color.g = 1.0F;
        text.color.b = 1.0F;
        text.color.a = 1.0F;
        text.text = class_name + " " + cv::format("%.2fm", depth_val);
        text.lifetime = rclcpp::Duration(0, 500000000).to_msg();
        markers.markers.push_back(text);

        marker_id++;
      }

      if (pointcloud_pub_ != nullptr && !inlier_points.empty()) {
        all_inlier_points.insert(all_inlier_points.end(), inlier_points.begin(), inlier_points.end());
      }
    }

    detections_pub_->publish(det_array);

    if (annotated_pub_ != nullptr && !annotated.empty()) {
      auto out_msg = cv_bridge::CvImage(msg->header, "bgr8", annotated).toImageMsg();
      annotated_pub_->publish(*out_msg);
    }

    if (marker_pub_ != nullptr && !markers.markers.empty()) {
      marker_pub_->publish(markers);
    }

    if (pointcloud_pub_ != nullptr && !all_inlier_points.empty()) {
      pointcloud_pub_->publish(build_pointcloud2(msg->header, all_inlier_points));
    }

    if (depth_result_pub_ != nullptr && !depth_m.empty()) {
      cv::Mat vis = build_depth_vis(depth_m);
      auto out_msg = cv_bridge::CvImage(msg->header, "bgr8", vis).toImageMsg();
      depth_result_pub_->publish(*out_msg);
    }
  }

  std::unique_ptr<TensorRTEngine> engine_;

  float confidence_threshold_{0.5F};
  float depth_scale_{1000.0F};
  float min_depth_m_{0.1F};
  float max_depth_m_{2.0F};
  float default_detection_max_depth_m_{1.5F};
  float traffic_light_detection_max_depth_m_{2.0F};
  float depth_sampling_max_depth_m_{2.0F};
  float depth_bin_size_m_{0.03F};
  float depth_tolerance_m_{0.05F};
  int min_cluster_pixels_{10};
  int ransac_iterations_{50};
  float ransac_inlier_threshold_m_{0.05F};
  float ransac_min_inlier_ratio_{0.5F};
  bool publish_annotated_image_{false};
  bool publish_depth_result_{false};
  bool publish_markers_{true};
  bool publish_pointcloud_{false};

  std::mutex depth_mutex_;
  cv::Mat current_depth_m_;
  float fx_{0.0F};
  float fy_{0.0F};
  float cx_{0.0F};
  float cy_{0.0F};
  bool intrinsics_ready_{false};

  rclcpp::Publisher<qcar2_msgs::msg::Detection2DArray>::SharedPtr detections_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr annotated_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr depth_result_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pointcloud_pub_;

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr color_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_sub_;
};

}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<YoloDetectorNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
