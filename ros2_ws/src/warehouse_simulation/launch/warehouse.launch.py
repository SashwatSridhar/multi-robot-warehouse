import os

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node

from ament_index_python.packages import get_package_share_directory


def generate_launch_description():

    package_share = get_package_share_directory(
        'warehouse_simulation'
    )

    gazebo_resource_path = os.path.dirname(package_share)

    os.environ['GZ_SIM_RESOURCE_PATH'] = (
        gazebo_resource_path
        + ':'
        + os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    )

    world_file = os.path.join(
        package_share,
        'worlds',
        'warehouse.sdf'
    )

    bridge_config = os.path.join(
        package_share,
        'config',
        'bridge.yaml'
    )

    robot1_urdf = os.path.join(
        package_share,
        'urdf',
        'robot1.urdf'
    )

    robot2_urdf = os.path.join(
        package_share,
        'urdf',
        'robot2.urdf'
    )

    robot3_urdf = os.path.join(
        package_share,
        'urdf',
        'robot3.urdf'
    )


    # ========================================================
    # GAZEBO
    # ========================================================

    gazebo = ExecuteProcess(
        cmd=[
            'gz',
            'sim',
            '-r',
            world_file
        ],
        output='screen'
    )


    # ========================================================
    # ROS <-> GAZEBO BRIDGE
    # ========================================================

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='warehouse_bridge',
        parameters=[
            {
                'config_file': bridge_config
            }
        ],
        output='screen'
    )


    # ========================================================
    # ROBOT 1
    #
    # Initial position:
    #
    # q1 = [2, 2]
    # ========================================================

    robot1 = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-world', 'warehouse',
            '-name', 'robot1',
            '-file', robot1_urdf,
            '-x', '2.0',
            '-y', '2.0',
            '-z', '0.2'
        ],
        output='screen'
    )


    # ========================================================
    # ROBOT 2
    #
    # Initial position:
    #
    # q2 = [2, 6]
    # ========================================================

    robot2 = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-world', 'warehouse',
            '-name', 'robot2',
            '-file', robot2_urdf,
            '-x', '2.0',
            '-y', '6.0',
            '-z', '0.2'
        ],
        output='screen'
    )


    # ========================================================
    # ROBOT 3
    #
    # Initial position:
    #
    # q3 = [12, 9]
    # ========================================================

    robot3 = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-world', 'warehouse',
            '-name', 'robot3',
            '-file', robot3_urdf,
            '-x', '12.0',
            '-y', '9.0',
            '-z', '0.2',
            '-Y', '3.14159'
        ],
        output='screen'
    )


    return LaunchDescription([
        gazebo,
        bridge,
        robot1,
        robot2,
        robot3
    ])
