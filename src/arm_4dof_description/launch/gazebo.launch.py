import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription, RegisterEventHandler, TimerAction
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import Command
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_share = get_package_share_directory('arm_4dof_description')
    moveit_pkg_share = get_package_share_directory('arm_4dof_moveit_config')

    urdf_path = os.path.join(pkg_share, 'urdf', 'arm_4dof.urdf')
    table_urdf_path = os.path.join(pkg_share, 'urdf', 'table.urdf')
    piece_sdf_path = os.path.join(pkg_share, 'urdf', 'puzzle_piece.sdf')

    robot_description = ParameterValue(Command(['cat ', urdf_path]), value_type=str)

    use_sim_time_param = SetParameter(name='use_sim_time', value=True)

    start_gazebo = ExecuteProcess(
        cmd=['gazebo', '--verbose', '-s', 'libgazebo_ros_init.so', '-s', 'libgazebo_ros_factory.so'],
        output='screen'
    )

    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description, 'use_sim_time': True}]
    )

    spawn_entity = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=['-topic', 'robot_description', '-entity', 'arm_4dof'],
        output='screen'
    )

    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager"],
        output="screen"
    )

    arm_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["arm_controller", "--controller-manager", "/controller_manager"],
        output="screen"
    )

    load_joint_state_broadcaster = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=spawn_entity,
            on_exit=[joint_state_broadcaster_spawner],
        )
    )

    load_arm_controller = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=joint_state_broadcaster_spawner,
            on_exit=[arm_controller_spawner],
        )
    )

    # الطاولة أولاً لتستقر تماماً
    spawn_table = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=['-file', table_urdf_path, '-entity', 'puzzle_board', '-x', '0.26', '-y', '0.0', '-z', '0.025'],
        output='screen'
    )

    # القطعتين فوق سطح اللوحة بوضوح (z = 0.10)
    spawn_piece_1 = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=['-file', piece_sdf_path, '-entity', 'red_piece_1', '-x', '0.24', '-y', '-0.04', '-z', '0.10'],
        output='screen'
    )

    spawn_piece_2 = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=['-file', piece_sdf_path, '-entity', 'red_piece_2', '-x', '0.24', '-y', '0.04', '-z', '0.10'],
        output='screen'
    )

    delayed_table_spawn = TimerAction(
        period=1.5,
        actions=[spawn_table]
    )

    delayed_pieces_spawn = TimerAction(
        period=3.0,
        actions=[spawn_piece_1, spawn_piece_2]
    )

    move_group_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(moveit_pkg_share, 'launch', 'move_group.launch.py')
        ),
        launch_arguments={'use_sim_time': 'true'}.items()
    )

    rviz_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(moveit_pkg_share, 'launch', 'moveit_rviz.launch.py')
        ),
        launch_arguments={'use_sim_time': 'true'}.items()
    )

    camera_node = Node(
        package='arm_4dof_description',
        executable='camera_node',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    move_arm_node = Node(
        package='arm_4dof_description',
        executable='move_arm',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    start_vision_and_arm = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=arm_controller_spawner,
            on_exit=[camera_node, move_arm_node],
        )
    )

    return LaunchDescription([
        use_sim_time_param,
        start_gazebo,
        robot_state_publisher_node,
        spawn_entity,
        load_joint_state_broadcaster,
        load_arm_controller,
        start_vision_and_arm,
        delayed_table_spawn,
        delayed_pieces_spawn,
        move_group_launch,
        rviz_launch
    ])
