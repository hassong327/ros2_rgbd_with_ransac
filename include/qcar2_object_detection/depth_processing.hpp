#pragma once

#include <opencv2/core.hpp>

#include <optional>
#include <tuple>
#include <vector>

namespace qcar2_object_detection
{

cv::Mat histogram_depth_cluster(
  const cv::Mat & depth_roi,
  float bin_size_m = 0.03F,
  float min_depth_m = 0.1F,
  float max_depth_m = 3.0F,
  float tolerance_m = 0.05F);

std::vector<cv::Point3f> backproject_to_3d(
  const cv::Mat & depth_image,
  const cv::Mat & mask,
  const cv::Rect & bbox,
  float fx,
  float fy,
  float cx,
  float cy);

std::tuple<std::optional<cv::Point3f>, std::vector<cv::Point3f>> ransac_centroid(
  const std::vector<cv::Point3f> & points,
  int iterations = 50,
  float inlier_threshold_m = 0.05F,
  float min_inlier_ratio = 0.5F);

}  // namespace qcar2_object_detection
