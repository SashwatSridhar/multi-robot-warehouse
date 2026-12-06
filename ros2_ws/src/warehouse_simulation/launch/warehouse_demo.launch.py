"""
One-command warehouse pallet-transfer demo.

    ros2 launch warehouse_simulation warehouse_demo.launch.py

Start-up sequence
    0 s   resource paths set, Gazebo starts with worlds/warehouse.sdf
          (warehouse, zones, racks, both pallets). Simulation runs immediately.
    ...   a small shell loop waits until the world's /world/warehouse/create
          service exists (Gazebo is really up), then:
    +0 s  ros_gz_bridge starts (cmd_vel, odom, clock from config/bridge.yaml)
          robot1, robot2, robot3 are spawned at the poses given by the
          robotN_odom_origin lines of warehouse_controller/config/controller.yaml
    +4 s  controller_node and pallet_transport_node start
          (+ best-effort GUI overview camera)

Arguments
    gui:=true|false             Gazebo GUI (false = headless server only)
    controller:=true|false      false = world + robots + bridge only
    pallet_backend:=gz|ros      how pallet poses reach Gazebo (see README)
    camera_overview:=true|false move the GUI camera to a top-down overview
"""

import math
import os
import re
import tempfile

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable,
                            TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

WORLD_NAME = 'warehouse'
ROBOTS = ('robot1', 'robot2', 'robot3')
SPAWN_Z = 0.2                  # dropped from 0.2 m, as in the original launch

# Body colour of each robot (replaces the URDF's "silver" so the robots are easy to tell apart).
# Same colours as the flags / floor discs in worlds/warehouse.sdf.
ROBOT_COLORS = {'robot1': (0.85, 0.12, 0.10),     # R1 red
                'robot2': (0.45, 0.15, 0.75),     # R2 purple
                'robot3': (0.95, 0.10, 0.65)}     # R3 magenta

# Blocks until Gazebo's world services exist (max ~2 min), exit code 0 on success.
WAIT_FOR_GAZEBO = (
    'for i in $(seq 1 120); do '
    'if gz service -l 2>/dev/null | grep -q "^/world/%s/create$"; then exit 0; fi; '
    'sleep 0.5; done; '
    'echo "[warehouse_demo] timed out waiting for Gazebo world %s" >&2; exit 1'
    % (WORLD_NAME, WORLD_NAME))


def _load_robot_origins(controller_yaml):
    """robotN_odom_origin = [x, y, yaw] from the /** block of controller.yaml."""
    with open(controller_yaml, 'r') as fh:
        data = yaml.safe_load(fh)
    try:
        params = data['/**']['ros__parameters']
        return [list(map(float, params['%s_odom_origin' % name])) for name in ROBOTS]
    except (KeyError, TypeError) as exc:
        raise RuntimeError(
            'controller.yaml must define robot1/2/3_odom_origin under /**: ros__parameters '
            '(%s)' % exc)


def _prepare_urdf(name, sim_share, absolute_meshes=True, tint=True, out_dir=None):
    """
    Writes /tmp/warehouse_demo_urdf/<name>.urdf, a copy of urdf/<name>.urdf in which
      * package://warehouse_simulation/...  ->  file:///abs/path/...   (the meshes can no longer
        fail to resolve because of GZ_SIM_RESOURCE_PATH), and
      * the "silver" material is the robot's identification colour.
    The original URDF in the package is never modified.
    Returns (path_to_spawn, [log lines]).
    """
    src = os.path.join(sim_share, 'urdf', name + '.urdf')
    notes = []
    try:
        with open(src, 'r') as fh:
            text = fh.read()
    except OSError as exc:
        return src, ['[warehouse_demo] WARNING cannot read %s (%s); spawning the original file' % (src, exc)]

    if absolute_meshes:
        text = text.replace('package://warehouse_simulation/', 'file://' + sim_share + '/')
    if tint and name in ROBOT_COLORS:
        r, g, b = ROBOT_COLORS[name]
        text, n = re.subn(r'(<material\s+name="silver"\s*>\s*<color\s+rgba=")[^"]*(")',
                          r'\g<1>%.3f %.3f %.3f 1\g<2>' % (r, g, b), text)
        if n == 0:
            notes.append('[warehouse_demo] note: no "silver" material in %s.urdf, body colour unchanged' % name)

    missing = []
    for uri in re.findall(r'filename="([^"]+)"', text):
        if uri.startswith('file://') and not os.path.isfile(uri[len('file://'):]):
            missing.append(uri[len('file://'):])
    for path in sorted(set(missing)):
        notes.append('[warehouse_demo] WARNING mesh file not found (robot will be missing parts): %s' % path)

    out_dir = out_dir or os.path.join(tempfile.gettempdir(), 'warehouse_demo_urdf')
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, name + '.urdf')
    with open(dst, 'w') as fh:
        fh.write(text)
    return dst, notes


def _overview_camera_request():
    """Pose looking at the action (x 1..14, y 1..10) from the south, closer than before."""
    eye = (8.0, -1.5, 13.0)
    look = (8.0, 5.5, 0.0)
    dx, dy, dz = (look[0] - eye[0], look[1] - eye[1], look[2] - eye[2])
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))          # positive = looking down
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    qx, qy, qz, qw = -sp * sy, sp * cy, cp * sy, cp * cy
    return ('pose: {position: {x: %.3f, y: %.3f, z: %.3f}, '
            'orientation: {x: %.5f, y: %.5f, z: %.5f, w: %.5f}}'
            % (eye[0], eye[1], eye[2], qx, qy, qz, qw))


def _launch_setup(context):
    gui = LaunchConfiguration('gui').perform(context).lower() == 'true'
    with_controller = LaunchConfiguration('controller').perform(context).lower() == 'true'
    backend = LaunchConfiguration('pallet_backend').perform(context).lower()
    camera = LaunchConfiguration('camera_overview').perform(context).lower() == 'true'
    if backend not in ('gz', 'ros'):
        raise RuntimeError("pallet_backend must be 'gz' or 'ros', got '%s'" % backend)

    sim_share = get_package_share_directory('warehouse_simulation')
    ctrl_share = get_package_share_directory('warehouse_controller')
    ros_gz_sim_share = get_package_share_directory('ros_gz_sim')

    world = os.path.join(sim_share, 'worlds', 'warehouse.sdf')
    bridge_cfg = os.path.join(sim_share, 'config', 'bridge.yaml')
    controller_yaml = os.path.join(ctrl_share, 'config', 'controller.yaml')
    origins = _load_robot_origins(controller_yaml)

    # Gazebo must find   package://warehouse_simulation/meshes/...   (robot URDFs)
    # and                model://empty_pallet, model://full_pallet, model://warehouse_rack
    resource_path = os.pathsep.join(
        [os.path.dirname(sim_share), os.path.join(sim_share, 'models')]
        + ([os.environ['GZ_SIM_RESOURCE_PATH']] if os.environ.get('GZ_SIM_RESOURCE_PATH') else []))

    absolute = LaunchConfiguration('absolute_meshes').perform(context).lower() == 'true'
    tint = LaunchConfiguration('tint_robots').perform(context).lower() == 'true'
    spawn_files, urdf_notes = {}, []
    for name in ROBOTS:
        spawn_files[name], notes = _prepare_urdf(name, sim_share, absolute, tint)
        urdf_notes.extend(notes)

    actions = [
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', resource_path),
        LogInfo(msg='[warehouse_demo] robot URDFs spawned from: %s' % spawn_files),
    ] + [LogInfo(msg=n) for n in urdf_notes] + [
        LogInfo(msg='[warehouse_demo] world: %s' % world),
        LogInfo(msg='[warehouse_demo] robot spawn poses (from controller.yaml): %s'
                % {n: o for n, o in zip(ROBOTS, origins)}),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(ros_gz_sim_share, 'launch', 'gz_sim.launch.py')),
            launch_arguments={
                'gz_args': '-r -v 2 %s%s' % ('' if gui else '-s ', world),
                'on_exit_shutdown': 'true',
            }.items()),
    ]

    wait = ExecuteProcess(cmd=['bash', '-c', WAIT_FOR_GAZEBO], name='wait_for_gazebo',
                          output='screen')

    def after_gazebo(event, _context):
        if event.returncode != 0:
            return [LogInfo(msg='[warehouse_demo] Gazebo did not come up - shutting down'),
                    EmitEvent(event=Shutdown(reason='Gazebo world not available'))]

        started = [
            Node(package='ros_gz_bridge', executable='parameter_bridge',
                 name='gz_bridge', output='screen',
                 parameters=[{'config_file': bridge_cfg}]),
        ]
        if backend == 'ros':
            started.append(Node(
                package='ros_gz_bridge', executable='parameter_bridge',
                name='set_pose_service_bridge', output='screen',
                arguments=['/world/%s/set_pose@ros_gz_interfaces/srv/SetEntityPose'
                           '@gz.msgs.Pose@gz.msgs.Boolean' % WORLD_NAME]))

        for name, (x, y, yaw) in zip(ROBOTS, origins):
            started.append(Node(
                package='ros_gz_sim', executable='create', name='spawn_' + name,
                output='screen',
                arguments=['-world', WORLD_NAME, '-name', name,
                           '-file', spawn_files[name],
                           '-x', str(x), '-y', str(y), '-z', str(SPAWN_Z), '-Y', str(yaw)]))

        late = []
        if with_controller:
            late.append(Node(
                package='warehouse_controller', executable='controller_node',
                name='warehouse_controller', output='screen', emulate_tty=True,
                parameters=[controller_yaml, {'use_sim_time': True}]))
            late.append(Node(
                package='warehouse_controller', executable='pallet_transport_node',
                name='pallet_transport', output='screen', emulate_tty=True,
                parameters=[controller_yaml, {'use_sim_time': True, 'backend': backend,
                                              'world_name': WORLD_NAME}]))
        if gui and camera:
            late.append(ExecuteProcess(
                cmd=['gz', 'service', '-s', '/gui/move_to/pose',
                     '--reqtype', 'gz.msgs.GUICamera', '--reptype', 'gz.msgs.Boolean',
                     '--timeout', '3000', '--req', _overview_camera_request()],
                name='overview_camera', output='log'))
        started.append(TimerAction(period=4.0, actions=late))
        return started

    actions.append(wait)
    actions.append(RegisterEventHandler(OnProcessExit(target_action=wait, on_exit=after_gazebo)))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true',
                              description='Show the Gazebo GUI (false: headless server only)'),
        DeclareLaunchArgument('controller', default_value='true',
                              description='Start controller_node and pallet_transport_node'),
        DeclareLaunchArgument('pallet_backend', default_value='gz',
                              description="Pallet pose transport: 'gz' (Python bindings) "
                                          "or 'ros' (ros_gz_bridge service bridge)"),
        DeclareLaunchArgument('absolute_meshes', default_value='true',
                              description='Spawn robots from a copy of the URDF with absolute file:// '
                                          'mesh paths (false: keep package:// URIs)'),
        DeclareLaunchArgument('tint_robots', default_value='true',
                              description='Colour R1 red, R2 purple, R3 magenta (false: original silver)'),
        DeclareLaunchArgument('camera_overview', default_value='true',
                              description='Move the GUI camera to an overview pose (best effort)'),
        OpaqueFunction(function=_launch_setup),
    ])
