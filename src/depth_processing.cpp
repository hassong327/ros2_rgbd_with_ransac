#include "qcar2_object_detection/depth_processing.hpp"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>

namespace qcar2_object_detection
{

cv::Mat histogram_depth_cluster(
  const cv::Mat & depth_roi,
  float bin_size_m,
  float min_depth_m,
  float max_depth_m,
  float tolerance_m)
{
  cv::Mat mask = cv::Mat::zeros(depth_roi.size(), CV_8U);
  if (depth_roi.empty()) {
    return mask;
  }

  const int num_bins = std::max(
    1,
    static_cast<int>(std::ceil((max_depth_m - min_depth_m) / bin_size_m)));
  std::vector<int> counts(static_cast<std::size_t>(num_bins), 0);

  for (int y = 0; y < depth_roi.rows; ++y) {
    const auto * row = depth_roi.ptr<float>(y);
    for (int x = 0; x < depth_roi.cols; ++x) {
      const float depth = row[x];
      if (depth > min_depth_m && depth <= max_depth_m) {
        int idx = static_cast<int>((depth - min_depth_m) / bin_size_m);
        idx = std::clamp(idx, 0, num_bins - 1);
        counts[static_cast<std::size_t>(idx)]++;
      }
    }
  }

  const auto max_it = std::max_element(counts.begin(), counts.end());
  if (max_it == counts.end() || *max_it == 0) {
    return mask;
  }

  const int peak_idx = static_cast<int>(std::distance(counts.begin(), max_it));
  const float mode_depth = min_depth_m + (static_cast<float>(peak_idx) + 0.5F) * bin_size_m;

  for (int y = 0; y < depth_roi.rows; ++y) {
    const auto * row = depth_roi.ptr<float>(y);
    auto * mask_row = mask.ptr<std::uint8_t>(y);
    for (int x = 0; x < depth_roi.cols; ++x) {
      const float depth = row[x];
      if (
        depth > min_depth_m && depth <= max_depth_m &&
        depth >= mode_depth - tolerance_m &&
        depth <= mode_depth + tolerance_m)
      {
        mask_row[x] = 255;
      }
    }
  }

  return mask;
}

std::vector<cv::Point3f> backproject_to_3d(
  const cv::Mat & depth_image,
  const cv::Mat & mask,
  const cv::Rect & bbox,
  float fx,
  float fy,
  float cx,
  float cy)
{
  std::vector<cv::Point3f> points;
  if (depth_image.empty() || mask.empty()) {
    return points;
  }

  for (int local_y = 0; local_y < mask.rows; ++local_y) {
    const auto * mask_row = mask.ptr<std::uint8_t>(local_y);
    for (int local_x = 0; local_x < mask.cols; ++local_x) {
      if (mask_row[local_x] == 0) {
        continue;
      }
      const int u = bbox.x + local_x;
      const int v = bbox.y + local_y;
      const float z = depth_image.at<float>(v, u);
      if (z <= 0.0F) {
        continue;
      }
      const float x = (static_cast<float>(u) - cx) * z / fx;
      const float y = (static_cast<float>(v) - cy) * z / fy;
      points.emplace_back(x, y, z);
    }
  }

  return points;
}

std::tuple<std::optional<cv::Point3f>, std::vector<cv::Point3f>> ransac_centroid(
  const std::vector<cv::Point3f> & points,
  int iterations,
  float inlier_threshold_m,
  float min_inlier_ratio)
{
  if (points.empty()) {
    return {std::nullopt, {}};
  }

  if (points.size() <= 3U) {
    cv::Point3f centroid(0.0F, 0.0F, 0.0F);
    for (const auto & pt : points) {
      centroid += pt;
    }
    centroid *= (1.0F / static_cast<float>(points.size()));
    return {centroid, points};
  }

  std::mt19937 rng(std::random_device{}());
  const int sample_size = std::max(1, std::min(3, static_cast<int>(points.size() / 4U)));
  std::vector<int> indices(points.size());
  std::iota(indices.begin(), indices.end(), 0);

  int best_inlier_count = 0;
  std::vector<std::uint8_t> best_mask(points.size(), 0);

  for (int iter = 0; iter < iterations; ++iter) {
    std::shuffle(indices.begin(), indices.end(), rng);
    cv::Point3f candidate(0.0F, 0.0F, 0.0F);
    for (int i = 0; i < sample_size; ++i) {
      candidate += points[static_cast<std::size_t>(indices[static_cast<std::size_t>(i)])];
    }
    candidate *= (1.0F / static_cast<float>(sample_size));

    std::vector<std::uint8_t> current_mask(points.size(), 0);
    int current_inliers = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
      const cv::Point3f diff = points[i] - candidate;
      const float dist = std::sqrt(diff.dot(diff));
      if (dist < inlier_threshold_m) {
        current_mask[i] = 1;
        current_inliers++;
      }
    }

    if (current_inliers > best_inlier_count) {
      best_inlier_count = current_inliers;
      best_mask = std::move(current_mask);
    }
  }

  std::vector<cv::Point3f> inlier_points;
  if (best_inlier_count < static_cast<int>(min_inlier_ratio * static_cast<float>(points.size()))) {
    inlier_points = points;
  } else {
    inlier_points.reserve(static_cast<std::size_t>(best_inlier_count));
    for (std::size_t i = 0; i < points.size(); ++i) {
      if (best_mask[i] != 0) {
        inlier_points.push_back(points[i]);
      }
    }
  }

  if (inlier_points.empty()) {
    return {std::nullopt, {}};
  }

  cv::Point3f centroid(0.0F, 0.0F, 0.0F);
  for (const auto & pt : inlier_points) {
    centroid += pt;
  }
  centroid *= (1.0F / static_cast<float>(inlier_points.size()));
  return {centroid, inlier_points};
}

}  // namespace qcar2_object_detection
