from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # ── TensorRT engine ──
    engine_path_arg = DeclareLaunchArgument(
        'engine_path',
        default_value='best.engine',
        description='Path to the TensorRT .engine file (relative to package root)',
    )
    class_names_file_arg = DeclareLaunchArgument(
        'class_names_file',
        default_value='',
        description='Path to a text file with one class name per line',
    )

    # ── Topics ──
    input_topic_arg = DeclareLaunchArgument(
        'input_topic',
        default_value='/camera/color_image',
        description='RGB color image topic',
    )
    aligned_depth_topic_arg = DeclareLaunchArgument(
        'aligned_depth_topic',
        default_value='/camera/aligned_depth_to_color/image_raw',
        description='Hardware-aligned depth image topic',
    )
    camera_info_topic_arg = DeclareLaunchArgument(
        'camera_info_topic',
        default_value='/camera/aligned_depth_to_color/camera_info',
        description='CameraInfo topic for intrinsics',
    )

    # ── Inference ──
    confidence_threshold_arg = DeclareLaunchArgument(
        'confidence_threshold',
        default_value='0.5',
        description='YOLO confidence threshold',
    )

    # ── Depth ──
    depth_scale_arg = DeclareLaunchArgument(
        'depth_scale',
        default_value='1000.0',
        description='Depth raw value to meters conversion factor (e.g. 1000 for mm)',
    )
    min_depth_m_arg = DeclareLaunchArgument(
        'min_depth_m',
        default_value='0.1',
        description='Minimum valid depth in meters',
    )
    max_depth_m_arg = DeclareLaunchArgument(
        'max_depth_m',
        default_value='2.0',
        description='Maximum valid depth in meters',
    )
    default_detection_max_depth_m_arg = DeclareLaunchArgument(
        'default_detection_max_depth_m',
        default_value='1.5',
        description='Max depth for default object classes',
    )
    traffic_light_detection_max_depth_m_arg = DeclareLaunchArgument(
        'traffic_light_detection_max_depth_m',
        default_value='2.0',
        description='Max depth for traffic light classes',
    )

    # ── Histogram clustering ──
    depth_bin_size_m_arg = DeclareLaunchArgument(
        'depth_bin_size_m',
        default_value='0.03',
        description='Depth histogram bin size in meters',
    )
    depth_tolerance_m_arg = DeclareLaunchArgument(
        'depth_tolerance_m',
        default_value='0.05',
        description='Depth tolerance around mode for clustering',
    )
    min_cluster_pixels_arg = DeclareLaunchArgument(
        'min_cluster_pixels',
        default_value='10',
        description='Minimum pixels in depth cluster to accept detection',
    )

    # ── RANSAC ──
    ransac_iterations_arg = DeclareLaunchArgument(
        'ransac_iterations',
        default_value='50',
        description='RANSAC iterations for centroid estimation',
    )
    ransac_inlier_threshold_m_arg = DeclareLaunchArgument(
        'ransac_inlier_threshold_m',
        default_value='0.05',
        description='RANSAC inlier distance threshold (meters)',
    )
    ransac_min_inlier_ratio_arg = DeclareLaunchArgument(
        'ransac_min_inlier_ratio',
        default_value='0.5',
        description='Minimum inlier ratio for RANSAC acceptance',
    )

    # ── Visualization ──
    publish_annotated_image_arg = DeclareLaunchArgument(
        'publish_annotated_image',
        default_value='false',
        description='Publish annotated debug image',
    )
    publish_depth_result_arg = DeclareLaunchArgument(
        'publish_depth_result',
        default_value='false',
        description='Publish depth visualization image',
    )
    publish_markers_arg = DeclareLaunchArgument(
        'publish_markers',
        default_value='true',
        description='Publish MarkerArray to /yolo_markers for RViz',
    )
    publish_pointcloud_arg = DeclareLaunchArgument(
        'publish_pointcloud',
        default_value='false',
        description='Publish PointCloud2 to /yolo_pointcloud for RViz',
    )

    yolo_detector_node = Node(
        package='qcar2_object_detection',
        executable='yolo_detector',
        name='yolo_detector',
        output='screen',
        parameters=[{
            'engine_path': LaunchConfiguration('engine_path'),
            'class_names_file': LaunchConfiguration('class_names_file'),
            'input_topic': LaunchConfiguration('input_topic'),
            'aligned_depth_topic': LaunchConfiguration('aligned_depth_topic'),
            'camera_info_topic': LaunchConfiguration('camera_info_topic'),
            'confidence_threshold': LaunchConfiguration('confidence_threshold'),
            'depth_scale': LaunchConfiguration('depth_scale'),
            'min_depth_m': LaunchConfiguration('min_depth_m'),
            'max_depth_m': LaunchConfiguration('max_depth_m'),
            'default_detection_max_depth_m': LaunchConfiguration('default_detection_max_depth_m'),
            'traffic_light_detection_max_depth_m': LaunchConfiguration('traffic_light_detection_max_depth_m'),
            'depth_bin_size_m': LaunchConfiguration('depth_bin_size_m'),
            'depth_tolerance_m': LaunchConfiguration('depth_tolerance_m'),
            'min_cluster_pixels': LaunchConfiguration('min_cluster_pixels'),
            'ransac_iterations': LaunchConfiguration('ransac_iterations'),
            'ransac_inlier_threshold_m': LaunchConfiguration('ransac_inlier_threshold_m'),
            'ransac_min_inlier_ratio': LaunchConfiguration('ransac_min_inlier_ratio'),
            'publish_annotated_image': LaunchConfiguration('publish_annotated_image'),
            'publish_depth_result': LaunchConfiguration('publish_depth_result'),
            'publish_markers': LaunchConfiguration('publish_markers'),
            'publish_pointcloud': LaunchConfiguration('publish_pointcloud'),
        }],
    )

    return LaunchDescription([
        engine_path_arg,
        class_names_file_arg,
        input_topic_arg,
        aligned_depth_topic_arg,
        camera_info_topic_arg,
        confidence_threshold_arg,
        depth_scale_arg,
        min_depth_m_arg,
        max_depth_m_arg,
        default_detection_max_depth_m_arg,
        traffic_light_detection_max_depth_m_arg,
        depth_bin_size_m_arg,
        depth_tolerance_m_arg,
        min_cluster_pixels_arg,
        ransac_iterations_arg,
        ransac_inlier_threshold_m_arg,
        ransac_min_inlier_ratio_arg,
        publish_annotated_image_arg,
        publish_depth_result_arg,
        publish_markers_arg,
        publish_pointcloud_arg,
        yolo_detector_node,
    ])
