import os
import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def robot_state_publisher_spawner(context, arm_type, robot_preset, collapse_internal_empty_links, emit_grasp_frame):
    arm_type_str = context.perform_substitution(arm_type)
    pkg_share = get_package_share_directory("openarm_description")
    
    # We resolve it to v2.0
    xacro_path = os.path.join(
        pkg_share,
        "assets",
        "robot",
        "openarm_v2.0",
        "urdf",
        "openarm_v20.urdf.xacro",
    )
    
    mappings = {
        "arm_type": "v20",
        "robot_preset": context.perform_substitution(robot_preset),
        "collapse_internal_empty_links": context.perform_substitution(collapse_internal_empty_links),
        "emit_grasp_frame": context.perform_substitution(emit_grasp_frame),
    }
    
    robot_description = xacro.process_file(xacro_path, mappings=mappings).toprettyxml(indent="  ")
    
    return [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": robot_description}],
        )
    ]

def generate_launch_description():
    arm_type_arg = DeclareLaunchArgument("arm_type", default_value="v20")
    robot_preset_arg = DeclareLaunchArgument("robot_preset", default_value="default_bimanual")
    rviz_config_arg = DeclareLaunchArgument("rviz_config", default_value="bimanual.rviz")
    collapse_arg = DeclareLaunchArgument("collapse_internal_empty_links", default_value="true")
    grasp_frame_arg = DeclareLaunchArgument("emit_grasp_frame", default_value="false")

    arm_type = LaunchConfiguration("arm_type")
    robot_preset = LaunchConfiguration("robot_preset")
    rviz_config = LaunchConfiguration("rviz_config")
    collapse = LaunchConfiguration("collapse_internal_empty_links")
    grasp_frame = LaunchConfiguration("emit_grasp_frame")

    pkg_share = get_package_share_directory("openarm_description")

    return LaunchDescription([
        arm_type_arg,
        robot_preset_arg,
        rviz_config_arg,
        collapse_arg,
        grasp_frame_arg,
        OpaqueFunction(
            function=robot_state_publisher_spawner,
            args=[arm_type, robot_preset, collapse, grasp_frame],
        ),
        # Custom wave node executing the waving motion
        Node(
            package="openarm_description",
            executable="wave_node.py",
            name="wave_node",
            output="screen"
        ),
        # RViz2
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            arguments=["--display-config", os.path.join(pkg_share, "rviz/bimanual.rviz")],
        ),
    ])
