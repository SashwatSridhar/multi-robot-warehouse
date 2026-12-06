#!/usr/bin/env python3
"""
Pallet transport (coordination level)  --  ROS 2 Jazzy / Gazebo Harmonic

WHAT THIS IS
    Two pallets are visual props in the Gazebo world (models full_pallet and
    empty_pallet, no collision geometry, gravity off). This node moves them
    every cycle by calling Gazebo's set_pose service, computing each pallet's
    pose from the robots' odometry:

        pallet_full  : centred on the R1/R2 team centre, long axis ALONG the
                       R1 -> R2 line (R1 and R2 stand at its two short ends).
        pallet_empty : held a small gap ahead of R3 (R3 "pushes" it),
                       long axis across R3's heading.

    Purely cosmetic extras (parameter `markers`): tag_robot1..3 (coloured disc
    + name flag that follow each robot) and label_full / label_empty (name
    boards beside each pallet) are moved the same way.

    A pallet is DELIVERED when its carrier is within a tolerance of its target
    and has been (almost) at rest for settle_time. From that moment the pallet
    is released: its final pose is sent a few more times and then NO further
    commands are sent, so it stays where it was left no matter what the robots
    do afterwards.

WHAT THIS IS NOT
    There is no grasping, contact or load physics. The pallets are teleported
    along the robots' motion ("coordination-level transport"). The robots are
    not slowed or loaded by the pallets; the controller is unaware of them.

BACKENDS (parameter `backend`)
    gz   (default) Python gz-transport bindings, service
                   /world/<world>/set_pose_vector (one request for both
                   pallets; falls back to /world/<world>/set_pose per pallet).
    ros            ROS service client for ros_gz_interfaces/srv/SetEntityPose on
                   /world/<world>/set_pose. Needs the service bridge, which
                   the launch file starts with  pallet_backend:=ros .

FRAMES
    Same convention as controller_node: each robot's odometry starts at (0, 0)
    in its own odom frame, so  world = origin + R(yaw0) * p_odom  with the
    robotN_odom_origin parameters (shared through config/controller.yaml).
"""

import math
from collections import deque

import numpy as np

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from nav_msgs.msg import Odometry

from warehouse_controller.controller_node import quaternion_to_yaw, wrap_angle


# ============================================================
# Pure logic (no ROS, no Gazebo): easy to unit test
# ============================================================

class Pallet:
    """Pose rule + delivery latch for one pallet."""

    def __init__(self, entity, label, carriers, target, tol, z, yaw_offset,
                 offset=(0.0, 0.0), settle_time=1.0, settle_dist=0.03,
                 final_repeats=5, label_offset=(0.0, 0.0)):
        self.entity = entity                    # Gazebo model name
        self.label = label                      # for log messages
        self.carriers = tuple(carriers)         # (0, 1) = team centre, (2,) = single robot
        self.target = np.array(target, dtype=float)   # carrier reference target (world)
        self.tol = float(tol)
        self.z = float(z)
        self.yaw_offset = float(yaw_offset)
        self.offset = np.array(offset, dtype=float)   # in the carrier frame (single carrier)
        self.settle_time = float(settle_time)
        self.settle_dist = float(settle_dist)
        self.final_repeats = int(final_repeats)
        # position of this pallet's name board relative to the pallet centre, in the CARRIER frame
        # (forward, left). Visual only.
        self.label_offset = np.array(label_offset, dtype=float)
        self.final_label = None

        self.delivered = False
        self.just_delivered = False
        self.final_pose = None
        self.repeats_left = 0
        self._history = deque()
        self._last_yaw = self.yaw_offset
        self._last_sent = None
        self._last_sent_t = -1e9

    # ---- geometry ----
    def reference(self, states):
        """Carrier reference point in the world frame."""
        pts = [states[i][:2] for i in self.carriers]
        return sum(pts) / len(pts)

    def pose(self, states):
        """(x, y, z, yaw) of the pallet for the current robot states."""
        if len(self.carriers) == 2:
            a, b = states[self.carriers[0]][:2], states[self.carriers[1]][:2]
            ref = 0.5 * (a + b)
            axis = b - a
            if float(np.linalg.norm(axis)) > 1e-3:
                self._last_yaw = wrap_angle(math.atan2(axis[1], axis[0]) + self.yaw_offset)
            return ref[0], ref[1], self.z, self._last_yaw

        x, y, th = states[self.carriers[0]]
        c, s = math.cos(th), math.sin(th)
        px = x + c * self.offset[0] - s * self.offset[1]
        py = y + s * self.offset[0] + c * self.offset[1]
        return px, py, self.z, wrap_angle(th + self.yaw_offset)

    def heading(self, states):
        """Direction the carrier(s) face. Team: perpendicular to the R1 -> R2 line (R1 on the right)."""
        if len(self.carriers) == 2:
            a, b = states[self.carriers[0]][:2], states[self.carriers[1]][:2]
            axis = b - a
            if float(np.linalg.norm(axis)) > 1e-3:
                self._last_heading = math.atan2(axis[1], axis[0]) - math.pi / 2.0
            return getattr(self, '_last_heading', 0.0)
        return float(states[self.carriers[0]][2])

    def label_pose(self, states):
        """(x, y) of the name board; frozen once the pallet is delivered."""
        if self.final_label is not None:
            return self.final_label
        px, py = self.pose(states)[:2]
        h = self.heading(states)
        c, s = math.cos(h), math.sin(h)
        return (px + c * self.label_offset[0] - s * self.label_offset[1],
                py + s * self.label_offset[0] + c * self.label_offset[1])

    # ---- delivery latch + what to send ----
    def update(self, t, states):
        """
        Returns the pose to command now, or None if nothing should be sent.
        Sets self.just_delivered for one call when the latch closes.
        """
        self.just_delivered = False

        if self.delivered:
            if self.repeats_left > 0:
                self.repeats_left -= 1
                return self.final_pose
            return None

        pose = self.pose(states)
        ref = self.reference(states)

        h = self._history
        h.append((t, ref))
        while len(h) > 1 and t - h[1][0] >= self.settle_time:
            h.popleft()
        at_rest = (t - h[0][0] >= self.settle_time and
                   float(np.linalg.norm(ref - h[0][1])) < self.settle_dist)
        if at_rest and float(np.linalg.norm(ref - self.target)) < self.tol:
            self.delivered = True
            self.just_delivered = True
            self.final_pose = pose
            self.final_label = self.label_pose(states)
            self.repeats_left = self.final_repeats
            return pose

        # skip a command that would not change anything (heartbeat every 1 s)
        if self._last_sent is not None and t - self._last_sent_t < 1.0:
            dp = math.hypot(pose[0] - self._last_sent[0], pose[1] - self._last_sent[1])
            dyaw = abs(wrap_angle(pose[3] - self._last_sent[3]))
            if dp < 1e-3 and dyaw < 1e-3:
                return None
        self._last_sent = pose
        self._last_sent_t = t
        return pose


def yaw_to_quaternion(yaw):
    return 0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)


# ============================================================
# Backends
# ============================================================

class BackendError(RuntimeError):
    pass


class GzTransportBackend:
    """gz-transport Python bindings -> UserCommands set_pose_vector / set_pose."""

    name = 'gz-transport (Python bindings)'

    def __init__(self, world, timeout_ms=250):
        try:
            from gz.transport13 import Node as GzNode
            from gz.msgs10.pose_pb2 import Pose
            from gz.msgs10.boolean_pb2 import Boolean
        except ImportError as exc:
            raise BackendError(
                'gz Python bindings not importable (%s). Install python3-gz-transport13 '
                'and python3-gz-msgs10, or launch with pallet_backend:=ros' % exc)
        try:
            from gz.msgs10.pose_v_pb2 import Pose_V
        except ImportError:
            Pose_V = None

        self._node = GzNode()
        self._Pose, self._Boolean, self._Pose_V = Pose, Boolean, Pose_V
        self._timeout = int(timeout_ms)
        self._svc_vec = '/world/%s/set_pose_vector' % world
        self._svc_one = '/world/%s/set_pose' % world
        self._form = None            # index of the request() call form that works

    @staticmethod
    def _fill(msg, name, pose):
        x, y, z, yaw = pose
        qx, qy, qz, qw = yaw_to_quaternion(yaw)
        msg.name = name
        msg.position.x, msg.position.y, msg.position.z = x, y, z
        msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = qx, qy, qz, qw

    def _request(self, service, req, req_cls):
        forms = (
            lambda: self._node.request(service, req, req_cls, self._Boolean, self._timeout),
            lambda: self._node.request(service, req, self._Boolean, self._timeout),
        )
        order = [self._form] if self._form is not None else range(len(forms))
        last_exc = None
        for k in order:
            try:
                result = forms[k]()
            except TypeError as exc:           # wrong call signature for this binding version
                last_exc = exc
                continue
            self._form = k
            if isinstance(result, tuple):
                ok = bool(result[0])
                if ok and len(result) > 1 and hasattr(result[1], 'data'):
                    ok = bool(result[1].data)
                return ok
            return bool(result)
        raise BackendError('gz-transport request() call failed: %s' % last_exc)

    def set_poses(self, poses):
        if not poses:
            return True
        if self._Pose_V is not None:
            req = self._Pose_V()
            for name, pose in poses.items():
                self._fill(req.pose.add(), name, pose)
            return self._request(self._svc_vec, req, self._Pose_V)
        ok = True
        for name, pose in poses.items():
            req = self._Pose()
            self._fill(req, name, pose)
            ok = self._request(self._svc_one, req, self._Pose) and ok
        return ok


class RosServiceBackend:
    """ros_gz_interfaces/srv/SetEntityPose through the ros_gz_bridge service bridge."""

    name = 'ROS service (ros_gz_bridge)'

    def __init__(self, node, world):
        try:
            from ros_gz_interfaces.srv import SetEntityPose
            from ros_gz_interfaces.msg import Entity
        except ImportError as exc:
            raise BackendError('ros_gz_interfaces not found (%s)' % exc)
        self._Srv = SetEntityPose
        self._model_type = getattr(Entity, 'MODEL', 2)
        self._client = node.create_client(SetEntityPose, '/world/%s/set_pose' % world)
        self._pending = {}
        self._failed = 0

    def set_poses(self, poses):
        if not self._client.service_is_ready():
            return False
        for name, pose in poses.items():
            fut = self._pending.get(name)
            if fut is not None:
                if not fut.done():
                    continue                    # previous request still in flight
                res = fut.result()
                if res is not None and not res.success:
                    self._failed += 1
            req = self._Srv.Request()
            req.entity.name = name
            req.entity.type = self._model_type
            x, y, z, yaw = pose
            qx, qy, qz, qw = yaw_to_quaternion(yaw)
            req.pose.position.x, req.pose.position.y, req.pose.position.z = x, y, z
            req.pose.orientation.x, req.pose.orientation.y = qx, qy
            req.pose.orientation.z, req.pose.orientation.w = qz, qw
            self._pending[name] = self._client.call_async(req)
        return self._failed == 0


# ============================================================
# ROS node
# ============================================================

class PalletTransportNode(Node):

    ROBOT_NAMES = ('robot1', 'robot2', 'robot3')

    def __init__(self):
        super().__init__('pallet_transport')
        p = self._param

        self.world = p('world_name', 'warehouse')
        backend_name = p('backend', 'gz')
        rate_hz = p('rate_hz', 30.0)
        z = p('pallet_z', 0.008)
        settle_time = p('settle_time', 1.0)
        settle_dist = p('settle_dist', 0.03)

        self.odom_origin = [
            self._vec3(p('robot1_odom_origin', [0.0, 0.0, 0.0])),
            self._vec3(p('robot2_odom_origin', [0.0, 0.0, 0.0])),
            self._vec3(p('robot3_odom_origin', [0.0, 0.0, 0.0])),
        ]

        self.markers_on = bool(p('markers', True))
        self.marker_entities = [p('tag_robot1_entity', 'tag_robot1'),
                                p('tag_robot2_entity', 'tag_robot2'),
                                p('tag_robot3_entity', 'tag_robot3')]
        self._marker_sent = {}
        self._marker_fail = 0

        full_target = p('full_delivery_target', [12.0, 4.0])
        empty_target = p('empty_delivery_target', [2.0, 4.0])
        self.pallets = [
            Pallet(p('full_entity', 'pallet_full'), 'FULL pallet', carriers=(0, 1),
                   target=full_target, tol=p('full_delivery_tol', 0.30), z=z,
                   yaw_offset=p('full_yaw_offset', 0.0),
                   settle_time=settle_time, settle_dist=settle_dist,
                   label_offset=p('full_label_offset', [1.7, 0.0])),
            Pallet(p('empty_entity', 'pallet_empty'), 'EMPTY pallet', carriers=(2,),
                   target=empty_target, tol=p('empty_delivery_tol', 0.30), z=z,
                   yaw_offset=p('empty_yaw_offset', math.pi / 2.0),
                   offset=p('empty_offset', [0.80, 0.0]),
                   settle_time=settle_time, settle_dist=settle_dist,
                   label_offset=p('empty_label_offset', [0.0, 1.6])),
        ]
        self.label_entities = [p('full_label_entity', 'label_full'),
                               p('empty_label_entity', 'label_empty')]

        # Backend
        try:
            if backend_name == 'gz':
                self.backend = GzTransportBackend(self.world)
            elif backend_name == 'ros':
                self.backend = RosServiceBackend(self, self.world)
            else:
                raise BackendError("backend must be 'gz' or 'ros', got %r" % backend_name)
        except BackendError as exc:
            self.get_logger().error('Pallet backend unavailable: %s' % exc)
            raise

        self.states = [None, None, None]
        self._failures = 0
        self._attached_logged = False
        self._summary_logged = False
        for i, name in enumerate(self.ROBOT_NAMES):
            self.create_subscription(
                Odometry, '/%s/odom' % name,
                lambda msg, idx=i: self._odom_callback(idx, msg), 10)

        # Wall-clock timer: keeps working while simulation time is frozen.
        self.timer = self.create_timer(
            1.0 / rate_hz, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

        self.get_logger().info(
            'Pallet transport started: backend=%s, world=%s, %.0f Hz, '
            'full -> %s tol %.2f, empty -> %s tol %.2f'
            % (self.backend.name, self.world, rate_hz,
               np.array(full_target).tolist(), self.pallets[0].tol,
               np.array(empty_target).tolist(), self.pallets[1].tol))

    # ---------------- helpers ----------------
    def _param(self, name, default):
        self.declare_parameter(name, default)
        return self.get_parameter(name).value

    @staticmethod
    def _vec3(value):
        arr = np.array(value, dtype=float)
        if arr.shape != (3,):
            raise ValueError('odom origin must be [x, y, yaw]')
        return arr

    def _now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom_callback(self, idx, msg):
        pos = msg.pose.pose.position
        yaw = quaternion_to_yaw(msg.pose.pose.orientation)
        if not (math.isfinite(pos.x) and math.isfinite(pos.y) and math.isfinite(yaw)):
            return
        x0, y0, yaw0 = self.odom_origin[idx]
        c, s = math.cos(yaw0), math.sin(yaw0)
        self.states[idx] = np.array([x0 + c * pos.x - s * pos.y,
                                     y0 + s * pos.x + c * pos.y,
                                     wrap_angle(yaw + yaw0)])

    # ---------------- main tick ----------------
    def _tick(self):
        if any(s is None for s in self.states):
            self.get_logger().info('Waiting for odometry before attaching pallets',
                                   throttle_duration_sec=2.0)
            return
        if all(p.delivered and p.repeats_left == 0 for p in self.pallets):
            if not self._summary_logged:
                self._summary_logged = True
                self.get_logger().info(self.summary_text())
            self._send_markers(heartbeat=False)  # pallets stay put; only a moving robot's marker is updated
            return

        if not self._attached_logged:
            self._attached_logged = True
            self.get_logger().info('Pallets attached: %s follows R1/R2 centre, %s follows R3'
                                   % (self.pallets[0].entity, self.pallets[1].entity))

        t = self._now_sec()
        poses = {}
        for pal in self.pallets:
            pose = pal.update(t, self.states)
            if pose is not None:
                poses[pal.entity] = pose
            if pal.just_delivered:
                self.get_logger().info(
                    '%s DELIVERED at (%.2f, %.2f), yaw %.0f deg; carrier target %s -> pallet released'
                    % (pal.label, pose[0], pose[1], math.degrees(pose[3]), pal.target.tolist()))

        self._send_markers(heartbeat=True)

        if poses:
            try:
                ok = self.backend.set_poses(poses)
            except BackendError as exc:
                self.get_logger().error('Pallet backend error: %s' % exc, throttle_duration_sec=5.0)
                ok = False
            if ok:
                self._failures = 0
            else:
                self._failures += 1
                if self._failures in (20, 200):
                    self.get_logger().error(
                        'set_pose failed %d times in a row (%s). Is the world named "%s"? '
                        'If it keeps failing relaunch with  pallet_backend:=ros'
                        % (self._failures, self.backend.name, self.world))

    def _send_markers(self, heartbeat):
        """Visual-only robot flags and pallet name boards. Sent in their own request so that a
        missing marker model can never disturb pallet transport."""
        if not self.markers_on or self._marker_fail >= 20:
            return
        t = self._now_sec()
        want = {}
        for ent, st in zip(self.marker_entities, self.states):
            want[ent] = (float(st[0]), float(st[1]), 0.0, 0.0)
        for ent, pal in zip(self.label_entities, self.pallets):
            lx, ly = pal.label_pose(self.states)
            want[ent] = (float(lx), float(ly), 0.0, 0.0)
        poses = {}
        for ent, pose in want.items():
            last = self._marker_sent.get(ent)
            if last is not None:
                moved = math.hypot(pose[0] - last[1][0], pose[1] - last[1][1]) >= 2e-3
                stale = heartbeat and (t - last[0]) >= 1.0
                if not (moved or stale):
                    continue
            poses[ent] = pose
        if not poses:
            return
        try:
            ok = self.backend.set_poses(poses)
        except BackendError:
            ok = False
        if ok:
            self._marker_fail = 0
            for ent, pose in poses.items():
                self._marker_sent[ent] = (t, pose)
        else:
            self._marker_fail += 1
            if self._marker_fail == 20:
                self.get_logger().warn(
                    'Marker models not found / set_pose failed: robot flags and pallet name boards '
                    'disabled (cosmetic only). Rebuild so the new worlds/warehouse.sdf is installed.')

    def summary_text(self):
        lines = ['', '=' * 62, ' PALLET SUMMARY', '=' * 62]
        for pal in self.pallets:
            x, y, _, yaw = pal.final_pose
            station = pal.target
            lines.append(' %-12s final centre (%.2f, %.2f), yaw %+.0f deg' % (pal.label, x, y, math.degrees(yaw)))
            lines.append('              distance to station %s: %.2f m (carrier reached it within %.2f m)'
                         % (station.tolist(), math.hypot(x - station[0], y - station[1]), pal.tol))
        lines.append(' Both pallets released: no further set_pose commands will be sent.')
        lines.append('=' * 62)
        return '\n'.join(lines)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PalletTransportNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
