from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("config", default_value="/app/configs/task2_circle.yaml"),
        DeclareLaunchArgument("mode", default_value="sim", description="sim | hardware"),
        DeclareLaunchArgument("autostart", default_value="false"),
        Node(package="pluto_swarm_ros", executable="swarm_node", output="screen",
             parameters=[{"config": LaunchConfiguration("config"), "mode": LaunchConfiguration("mode"),
                          "autostart": LaunchConfiguration("autostart")}]),
    ])
