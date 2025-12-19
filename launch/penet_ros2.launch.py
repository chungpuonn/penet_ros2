from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution

def generate_launch_description():
    default_params = PathJoinSubstitution([FindPackageShare('penet_ros2'), 'config', 'penet_ros2.yaml'])

    params_arg = DeclareLaunchArgument(
        'params',
        default_value=default_params,
        description='Path to params yaml'
    )

    node = Node(
        package='penet_ros2',
        executable='penet_node',
        name='penet_node',
        output='screen',
        parameters=[LaunchConfiguration('params')]
    )

    return LaunchDescription([params_arg, node])