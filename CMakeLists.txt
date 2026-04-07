cmake_minimum_required(VERSION 3.16)
project(qcar2_object_detection)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(OpenCV REQUIRED)
find_package(qcar2_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)

find_path(TENSORRT_INCLUDE_DIR
  NAMES NvInfer.h
  HINTS
    /usr/include
    /usr/include/aarch64-linux-gnu
    /usr/include/x86_64-linux-gnu
)

find_library(TENSORRT_LIBRARY
  NAMES nvinfer
  HINTS
    /usr/lib
    /usr/lib/aarch64-linux-gnu
    /usr/lib/x86_64-linux-gnu
)

find_library(CUDART_LIBRARY
  NAMES cudart
  HINTS
    /usr/lib
    /usr/lib/aarch64-linux-gnu
    /usr/lib/x86_64-linux-gnu
    /usr/local/cuda/lib64
)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
  message(FATAL_ERROR "TensorRT headers/libraries not found. Install libnvinfer-dev.")
endif()

if(NOT CUDART_LIBRARY)
  message(FATAL_ERROR "CUDA runtime library not found. Install libcudart.")
endif()

add_library(depth_processing STATIC
  src/depth_processing.cpp
)
target_include_directories(depth_processing PUBLIC
  include
  ${OpenCV_INCLUDE_DIRS}
)

add_library(tensorrt_engine STATIC
  src/tensorrt_engine.cpp
)
target_include_directories(tensorrt_engine PUBLIC
  include
  ${OpenCV_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(tensorrt_engine
  ${TENSORRT_LIBRARY}
  ${CUDART_LIBRARY}
)

add_executable(yolo_detector
  src/yolo_detector_node.cpp
)
target_include_directories(yolo_detector PRIVATE
  include
  ${OpenCV_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
)
ament_target_dependencies(yolo_detector
  ament_index_cpp
  cv_bridge
  geometry_msgs
  qcar2_msgs
  rclcpp
  sensor_msgs
  std_msgs
  visualization_msgs
)
target_link_libraries(yolo_detector
  depth_processing
  tensorrt_engine
  ${OpenCV_LIBS}
)

install(TARGETS
  yolo_detector
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  include/
  DESTINATION include/
)

install(DIRECTORY
  launch
  DESTINATION share/${PROJECT_NAME}
)

install(FILES
  package.xml
  best.engine
  best.onnx
  DESTINATION share/${PROJECT_NAME}
)

ament_export_include_directories(include)
ament_package()
