#!/usr/bin/env python3

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, IncludeLaunchDescription
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    turtlebot3_gazebo_pkg = get_package_share_directory('turtlebot3_gazebo')
    launch_file_dir = os.path.join(get_package_share_directory('turtlebot3_gazebo'), 'launch')
    ros_gz_sim = get_package_share_directory('ros_gz_sim')
    nav2_bringup_pkg = get_package_share_directory('nav2_bringup')
    nav2_rviz_config = os.path.join(nav2_bringup_pkg, 'rviz', 'nav2_default_view.rviz')

    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    map_pgm_path = LaunchConfiguration("map_pgm_path", default="/home/johngalt/map7.pgm")
    map_yaml_path = LaunchConfiguration("map_yaml_path", default="/home/johngalt/map7.yaml")

    pre_launch = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(turtlebot3_gazebo_pkg, 'launch', 'turtlebot3_house.launch.py')
            )
        )

    gz_topics_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='gz_topics_bridge',
        output='screen',
        arguments=[
            '/scan@sensor_msgs/msg/LaserScan@gz.msgs.LaserScan',
            '/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
            '/clock@rosgraph_msgs/msg/Clock@gz.msgs.Clock',
            '/world/default/dynamic_pose/info@tf2_msgs/msg/TFMessage@gz.msgs.Pose_V',
            '/world/default/dynamic_pose/info@tf2_msgs/msg/TFMessage@gz.msgs.Pose_V',
        ],
    )

    gz_service_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='gz_service_bridge',
        output='screen',
        arguments=[
            '/world/default/set_pose@ros_gz_interfaces/srv/SetEntityPose@gz.msgs.Pose@gz.msgs.Boolean'
        ],
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', nav2_rviz_config],
        output='screen'
    )

    transform = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_tf_map_to_odom',
        arguments=['0', '0', '0', '0', '0', '0', 'map', 'odom'],
        output='screen'
    )

    # motion_model_node = Node(
    #     package="particle_filter_ros2",
    #     executable="odom_motion_model_publisher.py",
    #     output='screen',
    #     parameters=[{}]
    #     )
    #
    # sensor_model_node = Node(
    #     package="particle_filter_ros2",
    #     executable="lf_sensor_model_publisher.py",
    #     output='screen',
    #     parameters=[{
    #         "map_pgm_path": map_pgm_path,
    #         "map_yaml_path": map_yaml_path
    #         }]
    #     )

    map_server = Node(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        output='screen',
        parameters=[{
            'yaml_filename': map_yaml_path,
            'use_sim_time': use_sim_time,
        }]
    )

    map_server_lifecycle = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_map',
        output='screen',
        parameters=[{
            'autostart': True,
            'node_names': ['map_server'],
            'use_sim_time': use_sim_time,
        }]
    )

    particle_filter_node = Node(
        package="particle_filter_ros2",
        executable="particle_filter_publisher.py",
        output='log',
        parameters=[{
            "map_pgm_path": map_pgm_path,
            "map_yaml_path": map_yaml_path
            }]
        )

    ld = LaunchDescription()
    ld.add_action(pre_launch)

    ld.add_action(gz_topics_bridge)
    ld.add_action(gz_service_bridge)

    ld.add_action(rviz)
    ld.add_action(transform)
    ld.add_action(map_server)
    ld.add_action(map_server_lifecycle)
    ld.add_action(particle_filter_node)

    return ld
