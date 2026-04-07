# qcar2_object_detection

ROS 2 C++ object detection node for QCar2 using a TensorRT `.engine` model.

## Overview

This package subscribes to RGB, aligned depth, and camera info topics, runs TensorRT inference on the RGB image, estimates per-object 3D position from the aligned depth image, and publishes `qcar2_msgs/Detection2DArray` plus optional debug topics.

## Build Requirements

- ROS 2 with `ament_cmake`
- `qcar2_msgs`
- `rclcpp`
- `sensor_msgs`
- `cv_bridge`
- `visualization_msgs`
- OpenCV
- TensorRT development libraries (`NvInfer.h`, `libnvinfer`)
- CUDA runtime library (`libcudart`)

## Repository Layout

- `src/yolo_detector_node.cpp`: ROS 2 node
- `src/tensorrt_engine.cpp`: TensorRT `.engine` loader and inference
- `src/depth_processing.cpp`: histogram clustering, backprojection, RANSAC centroid
- `launch/yolo_detector.launch.py`: launch entrypoint

## Build

```bash
source /opt/ros/<distro>/setup.bash
cd <ws>
colcon build --packages-select qcar2_msgs qcar2_object_detection
source install/setup.bash
```

## Run

```bash
ros2 launch qcar2_object_detection yolo_detector.launch.py
```

With explicit engine path:

```bash
ros2 launch qcar2_object_detection yolo_detector.launch.py \
  engine_path:=/absolute/path/to/best.engine
```

## Runtime Requirements

- A valid TensorRT engine file
- RGB topic, aligned depth topic, and camera info topic
- TensorRT and CUDA runtime available on the target system

Default topics:

- RGB: `/camera/color_image`
- Depth: `/camera/aligned_depth_to_color/image_raw`
- CameraInfo: `/camera/aligned_depth_to_color/camera_info`

## Main Parameters

- `engine_path`
- `class_names_file`
- `input_topic`
- `aligned_depth_topic`
- `camera_info_topic`
- `confidence_threshold`
- `depth_scale`
- `min_depth_m`
- `max_depth_m`
- `default_detection_max_depth_m`
- `traffic_light_detection_max_depth_m`
- `depth_bin_size_m`
- `depth_tolerance_m`
- `min_cluster_pixels`
- `ransac_iterations`
- `ransac_inlier_threshold_m`
- `ransac_min_inlier_ratio`
- `publish_annotated_image`
- `publish_depth_result`
- `publish_markers`
- `publish_pointcloud`

## Published Topics

- `/yolo_detections` as `qcar2_msgs/Detection2DArray`
- `/yolo_detection` as annotated `sensor_msgs/Image` when enabled
- `/depth_result` as debug `sensor_msgs/Image` when enabled
- `/yolo_markers` as `visualization_msgs/MarkerArray` when enabled
- `/yolo_pointcloud` as `sensor_msgs/PointCloud2` when enabled
