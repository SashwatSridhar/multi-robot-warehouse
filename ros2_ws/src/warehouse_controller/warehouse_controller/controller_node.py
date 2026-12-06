#!/usr/bin/env python3
"""
Warehouse multi-robot controller  (ROS 2 Jazzy / Gazebo Harmonic)

R1 + R2 : cooperative transport team, rigid 2 m formation, goal = shipping
R3      : empty-pallet robot, waypoint route around the transport corridor,
          yields to R1/R2 through a safety layer

------------------------------------------------------------------------
MATH SUMMARY (for the report)
------------------------------------------------------------------------
Notation: q_i = [x_i, y_i] position of robot i, theta_i heading.

1) Team center and rigid-formation error (R1, R2)

     q_c    = (q1 + q2) / 2
     a      = [cos(psi), sin(psi)]          unit axis pointing from R1 to R2
     Delta* = q1* - q2* = -d* a             desired relative position
     e_rel  = (q1 - q2) - Delta*            formation (shape) error vector

   With psi = pi/2 and d* = 2 this gives R1 = q_c - [0, 1], R2 = q_c + [0, 1],
   i.e. R1 = [12, 3], R2 = [12, 5] when q_c = [12, 4].

2) Potential function (planar, single-integrator level)

     Phi = k_c ||q_c - q_c*||^2  +  (k_f / 2) ||e_rel||^2

     u1 = -grad_q1 Phi =  k_c (q_c* - q_c) - k_f e_rel
     u2 = -grad_q2 Phi =  k_c (q_c* - q_c) + k_f e_rel

   The formation terms are equal and opposite, so the team center obeys
   q_c_dot = k_c (q_c* - q_c) and the shape obeys e_rel_dot = -2 k_f e_rel.
   The two loops are decoupled (a cascade): both converge exponentially.

   Why a VECTOR error and not the old scalar distance error?
   The distance potential 0.5 (||q1 - q2|| - d*)^2 has no stiffness against
   along-track slip: if R1 runs ahead of R2 by delta (pair axis perpendicular
   to the motion), the distance only changes by about delta^2 / (2 d*), which
   is second order, so the old formation term was ~0 exactly when R1 raced
   ahead. ||e_rel|| penalises slip, shear and rotation of the pair.

3) Practical modifications needed on a real differential-drive robot
     * u_c is saturated at v_team_max < v_max, so formation corrections always
       keep authority (the old code saturated everything at v_max).
     * u_c is divided by 1 + (||e_rel|| / e_ref)^2 : the team waits for the
       robot that is out of formation (virtual-leader slowdown).
     * both robots use the SAME heading gate min(cos e1, cos e2): if either
       robot is misaligned, the whole team slows down together.
     * the formation term is saturated at v_form_max (bounded).

4) Planar velocity -> unicycle (v, omega), per robot
     theta_d = atan2(u_y, u_x),  e = wrap(theta_d - theta)
     omega   = clip(k_theta e, +-omega_max)
     v       = clip(||u|| * max(0, cos e), 0, v_max)
   followed by a slew-rate limiter (acceleration limits) for smooth motion.

5) R3: waypoint route + yielding safety layer
     * cruise toward the next waypoint at constant speed (switch when within
       waypoint_tol), then proportional approach to the final goal.
     * the final approach into the packing station is held until both R1 and
       R2 have left the packing zone (x > packing_clear_x).
     * the obstacle seen by R3 is the SEGMENT from R1 to R2 (the footprint of
       the carried pallet), not two separate points: the closest point c on
       that segment is used. This prevents R3 from being steered through the
       gap between R1 and R2.
     * bounded, early-activating repulsion from c with a tangential
       (swirl) component so the robot steers around instead of backing up:
           s    = (d_avoid - max(d, d_hard)) / (d_avoid - d_hard)   in [0, 1]
           u_av = v_avoid_max s^2 (n + swirl t)
       n = unit vector away from the obstacle, t = n rotated 90 deg. The orbit
       direction (sign of t) is latched while avoidance is active.
     * forward-speed limiter: obstacle ahead inside d_slow -> speed ramps to
       zero at d_hard (rotation is still allowed, so R3 can turn away).
     * R3 has the lowest priority: only R3 steers around R1/R2, but R1/R2
       apply the same limiter to BOTH robots at once (team brake), so their
       formation is never distorted by avoidance.

   Activation distance reasoning (center to center):
     d_avoid ~ d_hard + (v3_max + v_team_max) * (pi/2) / omega_turn + margin
             ~ 1.1 + (0.5 + 0.35) * 1.57 / 1.0 + 0.4  ~ 2.8 m
------------------------------------------------------------------------
ASSUMPTIONS THAT DEPEND ON YOUR GAZEBO MODEL (see also notes in the reply)
------------------------------------------------------------------------
  * /robotN/odom poses are expressed in ONE common world frame, matching the
    coordinates used here. If each odom starts at (0, 0), set the
    robotN_odom_origin parameters = [spawn_x, spawn_y, spawn_yaw].
  * cmd_vel.linear.x is forward speed, cmd_vel.angular.z is yaw rate (rad/s).
  * Robot footprint is roughly 0.7 m x 0.45 m (circumscribed radius ~0.42 m).
    If your model is larger, increase d_hard / d_slow / d_avoid.
  * Odometry freshness is judged on the node clock. With use_sim_time:=true
    (the launch file does this) that is SIMULATION time, so a Gazebo / bridge
    / WSL2 hiccup that freezes /clock and /robotN/odom together is not
    mistaken for a dead sensor. A separate wall-clock guard
    (odom_wall_timeout) still catches the case where /clock itself is missing.
  * The control loop runs on a wall-clock timer so it keeps publishing even
    while simulation time is frozen.
"""

import math
import signal
import time

import numpy as np

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


EPS = 1e-6


# ============================================================
# Small math helpers
# ============================================================

def wrap_angle(angle):
    """Wrap an angle to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clip_norm(vec, max_norm):
    """Scale a vector down so that ||vec|| <= max_norm (direction preserved)."""
    norm = float(np.linalg.norm(vec))
    if norm > max_norm and norm > EPS:
        return vec * (max_norm / norm)
    return vec


def quaternion_to_yaw(q):
    """Planar yaw from a ROS quaternion (x, y, z, w)."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


# ============================================================
# Controller node
# ============================================================

class WarehouseController(Node):

    ROBOT_NAMES = ('robot1', 'robot2', 'robot3')

    def __init__(self):
        super().__init__('warehouse_controller')

        # ----------------------------------------------------
        # PARAMETERS (all overridable with --ros-args -p name:=value)
        # NOTE: pass decimals for float parameters (1.0, not 1).
        # ----------------------------------------------------
        p = self._param

        # Loop and safety
        self.rate_hz = p('control_rate_hz', 20.0)
        self.odom_timeout = p('odom_timeout', 1.5)          # [s] node clock (sim time)
        self.odom_wall_timeout = p('odom_wall_timeout', 10.0)  # [s] wall-clock backstop
        self.log_period = p('log_period', 1.0)              # [s]

        # Differential-drive limits (robot hard limits)
        self.v_max = p('v_max', 0.5)                        # [m/s]
        self.omega_max = p('omega_max', 1.5)                # [rad/s]
        self.k_theta = p('k_theta', 2.0)                    # heading gain
        self.u_deadband = p('u_deadband', 0.02)             # [m/s]
        self.a_lin = p('a_lin', 0.6)                        # [m/s^2] speed up
        self.a_brake = p('a_brake', 1.5)                    # [m/s^2] slow down
        self.a_ang = p('a_ang', 3.0)                        # [rad/s^2]

        # R1/R2 team
        self.d_desired = p('d_desired', 2.0)                # [m]
        self.axis_yaw = p('formation_axis_yaw', math.pi / 2.0)  # R1 -> R2
        self.team_goal = self._vec2(p('team_goal', [12.0, 4.0]), 'team_goal')
        self.k_c = p('k_c', 0.6)                            # team-goal gain
        self.k_f = p('k_f', 0.8)                            # formation gain
        self.v_team_max = p('v_team_max', 0.35)             # [m/s]
        self.v_form_max = p('v_form_max', 0.30)             # [m/s]
        self.form_slowdown_ref = p('form_slowdown_ref', 0.8)  # [m]
        self.team_tol_center = p('team_tol_center', 0.10)   # [m]
        self.team_tol_form = p('team_tol_form', 0.12)       # [m]

        # R3 route
        self.r3_goal = self._vec2(p('r3_goal', [2.0, 4.0]), 'r3_goal')
        self.r3_use_waypoints = p('r3_use_waypoints', True)
        wp = np.array(p('r3_waypoints', [3.0, 9.0]), dtype=float)
        if wp.size % 2 != 0:
            raise ValueError('r3_waypoints must be a flat list [x1, y1, x2, y2, ...]')
        self.r3_waypoints = wp.reshape(-1, 2)
        self.waypoint_tol = p('waypoint_tol', 0.50)         # [m]
        self.r3_v_cruise = p('r3_v_cruise', 0.45)           # [m/s]
        self.r3_k_goal = p('r3_k_goal', 0.8)
        self.r3_goal_tol = p('r3_goal_tol', 0.12)           # [m]
        self.packing_clear_x = p('packing_clear_x', 4.5)    # [m]

        # Collision avoidance (center-to-center distances)
        self.d_hard = p('d_hard', 1.1)                      # forward speed -> 0
        self.d_slow = p('d_slow', 2.0)                      # start slowing
        self.d_avoid = p('d_avoid', 2.8)                    # start steering
        self.v_avoid_max = p('v_avoid_max', 1.0)            # [m/s]
        self.swirl_gain = p('swirl_gain', 0.5)

        # Hysteresis: a latched "arrived" state is released only when the
        # error grows beyond release_factor * tolerance.
        self.release_factor = p('release_factor', 2.5)

        # Mission bookkeeping
        self.collision_clearance = p('collision_clearance', 0.7)  # [m] centre distance
        self.settle_time = p('settle_time', 1.0)            # [s] at rest before the summary

        # Optional odom-frame -> world-frame offsets [x, y, yaw]
        self.odom_origin = [
            self._vec3(p('robot1_odom_origin', [0.0, 0.0, 0.0]), 'robot1_odom_origin'),
            self._vec3(p('robot2_odom_origin', [0.0, 0.0, 0.0]), 'robot2_odom_origin'),
            self._vec3(p('robot3_odom_origin', [0.0, 0.0, 0.0]), 'robot3_odom_origin'),
        ]

        self._validate_parameters()

        self.dt = 1.0 / self.rate_hz
        a = np.array([math.cos(self.axis_yaw), math.sin(self.axis_yaw)])
        self.delta_star = -self.d_desired * a               # q1* - q2*

        # ----------------------------------------------------
        # STATE
        # ----------------------------------------------------
        self.states = [None, None, None]        # [x, y, theta] in world frame
        self.stamps = [None, None, None]        # node-clock time of last odom [s]
        self.wall_stamps = [None, None, None]   # monotonic wall time of last odom [s]
        self.last_cmd = [(0.0, 0.0)] * 3        # last published (v, omega)

        self.team_arrived = False
        self.r3_arrived = False
        self.r3_wp_index = 0
        self.r3_gate_open = False
        self.swirl_sign = 0.0                   # latched orbit direction (+1 / -1)
        self.shutdown_requested = False

        # Mission bookkeeping (for the end-of-mission summary)
        self.t_start = None                     # node-clock time of first valid tick
        self.t_all_arrived = None               # node-clock time both groups were latched
        self._settle_since = None
        self.mission_complete = False           # terminal: robots held at zero velocity
        self.min_clearance = float('inf')       # R3 centre -> R1-R2 segment [m]
        self.min_d12 = float('inf')             # R1-R2 centre distance [m]
        self.proximity_engaged = False          # R3 ever closer than d_slow
        self.collision_flag = False             # any centre distance < collision_clearance
        self.safety_stops = 0                   # stale-odometry stop episodes
        self._stale_active = False

        # ----------------------------------------------------
        # ROS INTERFACES  (topic names are fixed by the project)
        # ----------------------------------------------------
        self.cmd_pubs = []
        for i, name in enumerate(self.ROBOT_NAMES):
            self.create_subscription(
                Odometry, '/%s/odom' % name,
                lambda msg, idx=i: self._odom_callback(idx, msg), 10)
            self.cmd_pubs.append(
                self.create_publisher(Twist, '/%s/cmd_vel' % name, 10))

        # Wall-clock timer: the loop keeps running (and keeps publishing the
        # same commands) even if simulation time is momentarily frozen.
        self.timer = self.create_timer(
            self.dt, self.control_loop, clock=Clock(clock_type=ClockType.STEADY_TIME))

        self.get_logger().info(
            'Warehouse controller started: %.0f Hz, team goal %s, R3 goal %s, '
            'R3 waypoints %s' % (
                self.rate_hz, self.team_goal.tolist(), self.r3_goal.tolist(),
                self.r3_waypoints.tolist() if self.r3_use_waypoints else 'disabled'))

    # ========================================================
    # PARAMETER HELPERS
    # ========================================================

    def _param(self, name, default):
        self.declare_parameter(name, default)
        return self.get_parameter(name).value

    @staticmethod
    def _vec2(value, name):
        arr = np.array(value, dtype=float)
        if arr.shape != (2,):
            raise ValueError('%s must have exactly 2 elements' % name)
        return arr

    @staticmethod
    def _vec3(value, name):
        arr = np.array(value, dtype=float)
        if arr.shape != (3,):
            raise ValueError('%s must have exactly 3 elements [x, y, yaw]' % name)
        return arr

    def _validate_parameters(self):
        if self.rate_hz <= 0.0:
            raise ValueError('control_rate_hz must be > 0')
        if not (0.0 < self.d_hard < self.d_slow < self.d_avoid):
            raise ValueError('need 0 < d_hard < d_slow < d_avoid')
        if self.v_max <= 0.0 or self.omega_max <= 0.0:
            raise ValueError('v_max and omega_max must be > 0')
        if self.form_slowdown_ref <= EPS:
            raise ValueError('form_slowdown_ref must be > 0')
        if self.d_desired <= 0.0:
            raise ValueError('d_desired must be > 0')

    # ========================================================
    # ODOMETRY
    # ========================================================

    def _now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom_callback(self, idx, msg):
        pos = msg.pose.pose.position
        yaw = quaternion_to_yaw(msg.pose.pose.orientation)

        if not (math.isfinite(pos.x) and math.isfinite(pos.y) and math.isfinite(yaw)):
            self.get_logger().warn(
                'Ignoring non-finite odometry from %s' % self.ROBOT_NAMES[idx],
                throttle_duration_sec=5.0)
            return

        # Optional rigid transform odom -> world (identity by default).
        x0, y0, yaw0 = self.odom_origin[idx]
        c, s = math.cos(yaw0), math.sin(yaw0)
        self.states[idx] = np.array([
            x0 + c * pos.x - s * pos.y,
            y0 + s * pos.x + c * pos.y,
            wrap_angle(yaw + yaw0),
        ])
        self.stamps[idx] = self._now_sec()
        self.wall_stamps[idx] = time.monotonic()

    def _odometry_ok(self, now, wall_now):
        """
        True only if all three robots have fresh odometry.

        Freshness is measured on the node clock (simulation time when
        use_sim_time is true), so a freeze of Gazebo / the bridge that stops
        /clock and odometry together is not reported as a dead sensor. The
        wall-clock backstop catches a missing /clock. A stale episode is
        reported once, and its recovery once (no repeated warning spam).
        """
        missing = [self.ROBOT_NAMES[i] for i in range(3) if self.states[i] is None]
        if missing:
            self.get_logger().info(
                'Waiting for odometry from: %s' % ', '.join(missing),
                throttle_duration_sec=2.0)
            return False

        # Odometry that arrived before the first /clock message carries the
        # stamp 0 while the node clock then jumps to the simulation time.
        # Treat it as received "now" instead of reporting it as stale.
        for i in range(3):
            if self.stamps[i] <= 0.0 < now:
                self.stamps[i] = now

        stale = [self.ROBOT_NAMES[i] for i in range(3)
                 if (now - self.stamps[i] > self.odom_timeout or
                     wall_now - self.wall_stamps[i] > self.odom_wall_timeout)]
        if stale:
            if not self._stale_active:
                self._stale_active = True
                self._stale_since = wall_now
                self.safety_stops += 1
                self.get_logger().warn(
                    'Stale odometry (> %.1f s) from: %s -> commanding stop (safety stop #%d)'
                    % (self.odom_timeout, ', '.join(stale), self.safety_stops))
            else:
                self.get_logger().warn(
                    'Odometry still stale (%s) -> holding stop' % ', '.join(stale),
                    throttle_duration_sec=5.0)
            return False

        if self._stale_active:
            self._stale_active = False
            self.get_logger().info(
                'Odometry recovered after %.1f s -> resuming' % (wall_now - self._stale_since))
        return True

    # ========================================================
    # LOW-LEVEL: planar velocity -> unicycle
    # ========================================================

    def _heading_command(self, u, theta):
        """
        Returns (speed, heading_error, omega) for a desired planar velocity u.
        Below the dead-band the robot is told to hold still.
        """
        speed = float(np.linalg.norm(u))
        if speed < self.u_deadband:
            return 0.0, 0.0, 0.0

        theta_d = math.atan2(u[1], u[0])
        err = wrap_angle(theta_d - theta)
        omega = float(np.clip(self.k_theta * err, -self.omega_max, self.omega_max))
        return speed, err, omega

    @staticmethod
    def _slew(prev, target, max_up, max_down):
        """Rate limit: growing magnitude uses max_up, shrinking uses max_down."""
        limit = max_up if abs(target) > abs(prev) else max_down
        return prev + float(np.clip(target - prev, -limit, limit))

    def _send(self, idx, v, omega):
        """Slew-limit, saturate and publish one robot command."""
        if not (math.isfinite(v) and math.isfinite(omega)):
            self.get_logger().error(
                'Non-finite command for %s, sending zero' % self.ROBOT_NAMES[idx],
                throttle_duration_sec=2.0)
            v, omega = 0.0, 0.0

        v_prev, w_prev = self.last_cmd[idx]
        v = self._slew(v_prev, v, self.a_lin * self.dt, self.a_brake * self.dt)
        omega = self._slew(w_prev, omega, self.a_ang * self.dt, self.a_ang * self.dt)

        v = float(np.clip(v, 0.0, self.v_max))                  # never reverse
        omega = float(np.clip(omega, -self.omega_max, self.omega_max))

        self.last_cmd[idx] = (v, omega)
        msg = Twist()
        msg.linear.x = v
        msg.angular.z = omega
        self.cmd_pubs[idx].publish(msg)

    def _publish_stop(self):
        """Immediate zero command on all robots (no slew limiting)."""
        self.last_cmd = [(0.0, 0.0)] * 3
        for pub in self.cmd_pubs:
            pub.publish(Twist())

    # ========================================================
    # SAFETY LAYER
    # ========================================================

    def _proximity_factor(self, q, theta, q_other):
        """
        Forward-speed multiplier in [0, 1].
        1 = free. Falls to 0 as an obstacle AHEAD approaches d_hard.
        An obstacle abeam/behind does not slow the robot (bearing weighting).
        """
        delta = q_other - q
        d = float(np.linalg.norm(delta))
        if d >= self.d_slow:
            return 1.0
        if d < EPS:
            return 0.0

        ramp = float(np.clip((d - self.d_hard) / (self.d_slow - self.d_hard), 0.0, 1.0))
        bearing = wrap_angle(math.atan2(delta[1], delta[0]) - theta)
        ahead = max(0.0, math.cos(bearing))
        return 1.0 - ahead * (1.0 - ramp)

    def _avoidance_velocity(self, q, q_obs, u_goal):
        """
        Bounded repulsion with a swirl component. Zero beyond d_avoid.
        Magnitude <= v_avoid_max * sqrt(1 + swirl_gain^2) for ANY distance.

        The swirl (orbit) direction, clockwise or counter-clockwise around the
        obstacle, is chosen once when avoidance activates and then LATCHED
        until R3 is clear again. Re-evaluating it every cycle makes R3 chatter
        when it sits on the line between the obstacle and its goal.
        """
        delta = q - q_obs
        d = float(np.linalg.norm(delta))
        if d >= self.d_avoid:
            self.swirl_sign = 0.0                      # release latch
            return np.zeros(2)

        n = delta / d if d > EPS else np.array([1.0, 0.0])
        s = (self.d_avoid - max(d, self.d_hard)) / (self.d_avoid - self.d_hard)
        magnitude = self.v_avoid_max * s * s

        t = np.array([-n[1], n[0]])                    # n rotated +90 deg
        if self.swirl_sign == 0.0:
            self.swirl_sign = 1.0 if float(np.dot(t, u_goal)) >= 0.0 else -1.0
        return magnitude * (n + self.swirl_gain * self.swirl_sign * t)

    @staticmethod
    def _closest_point_on_segment(a, b, p):
        """Closest point to p on the segment a-b (safe when a == b)."""
        seg = b - a
        denom = float(np.dot(seg, seg))
        if denom < EPS:
            return a.copy()
        t = float(np.clip(np.dot(p - a, seg) / denom, 0.0, 1.0))
        return a + t * seg

    @staticmethod
    def _mean_heading(th1, th2):
        s = math.sin(th1) + math.sin(th2)
        c = math.cos(th1) + math.cos(th2)
        if abs(s) < EPS and abs(c) < EPS:
            return th1
        return math.atan2(s, c)

    # ========================================================
    # R1 / R2  TEAM CONTROLLER
    # ========================================================

    def _team_commands(self, q1, th1, q2, th2, q3):
        """Returns (v1, w1, v2, w2, diagnostics dict)."""
        q_c = 0.5 * (q1 + q2)
        e_c = self.team_goal - q_c
        center_err = float(np.linalg.norm(e_c))

        e_rel = (q1 - q2) - self.delta_star
        form_err = float(np.linalg.norm(e_rel))

        info = {'center_err': center_err, 'form_err': form_err}

        # ---- arrival latch with hysteresis ----
        if self.team_arrived:
            if (center_err > self.release_factor * self.team_tol_center or
                    form_err > self.release_factor * self.team_tol_form):
                self.team_arrived = False
                self.get_logger().warn('R1/R2 pushed out of goal region -> resuming control')
        elif center_err < self.team_tol_center and form_err < self.team_tol_form:
            self.team_arrived = True
            self.get_logger().info(
                'R1/R2 ARRIVED at shipping: center error %.3f m, formation error %.3f m'
                % (center_err, form_err))

        if self.team_arrived:
            return 0.0, 0.0, 0.0, 0.0, info

        # ---- team-center goal velocity (common to both robots) ----
        u_c = clip_norm(self.k_c * e_c, self.v_team_max)
        # Wait for the team to get back into shape before translating fast.
        u_c = u_c / (1.0 + (form_err / self.form_slowdown_ref) ** 2)

        # ---- rigid-formation velocity: equal and opposite, bounded ----
        u_f1 = clip_norm(-self.k_f * e_rel, self.v_form_max)
        u1 = u_c + u_f1
        u2 = u_c - u_f1

        # ---- planar -> unicycle with a COMMON heading gate ----
        s1, e1, w1 = self._heading_command(u1, th1)
        s2, e2, w2 = self._heading_command(u2, th2)
        gate = min(max(0.0, math.cos(e1)), max(0.0, math.cos(e2)))
        v1 = min(s1 * gate, self.v_max)
        v2 = min(s2 * gate, self.v_max)

        # ---- team brake for R3 ahead (same factor for both robots) ----
        c_pt = self._closest_point_on_segment(q1, q2, q3)   # pallet footprint
        brake = min(self._proximity_factor(q1, th1, q3),
                    self._proximity_factor(q2, th2, q3),
                    self._proximity_factor(c_pt, self._mean_heading(th1, th2), q3))
        info['brake'] = brake
        info['gate'] = gate
        return v1 * brake, w1, v2 * brake, w2, info

    # ========================================================
    # R3  WAYPOINT ROUTE + YIELDING AVOIDANCE
    # ========================================================

    def _r3_goal_velocity(self, q3, q1, q2):
        """Planar velocity that follows the waypoint list, then the goal."""
        # --- intermediate waypoints: constant-speed cruise ---
        if self.r3_use_waypoints:
            while self.r3_wp_index < len(self.r3_waypoints):
                wp = self.r3_waypoints[self.r3_wp_index]
                delta = wp - q3
                dist = float(np.linalg.norm(delta))
                if dist < self.waypoint_tol:
                    self.get_logger().info(
                        'R3 reached waypoint %d/%d %s'
                        % (self.r3_wp_index + 1, len(self.r3_waypoints), wp.tolist()))
                    self.r3_wp_index += 1
                    continue
                return self.r3_v_cruise * delta / max(dist, EPS)

        # --- final approach into packing: wait until R1/R2 have left ---
        if not self.r3_gate_open:
            if q1[0] > self.packing_clear_x and q2[0] > self.packing_clear_x:
                self.r3_gate_open = True
                self.get_logger().info('Packing zone clear -> R3 final approach released')
            else:
                self.get_logger().info(
                    'R3 holding: waiting for R1/R2 to leave packing zone (x > %.1f)'
                    % self.packing_clear_x, throttle_duration_sec=2.0)
                return np.zeros(2)

        # --- proportional approach to the final goal ---
        e = self.r3_goal - q3
        err = float(np.linalg.norm(e))

        if self.r3_arrived:
            if err > self.release_factor * self.r3_goal_tol:
                self.r3_arrived = False
        elif err < self.r3_goal_tol:
            self.r3_arrived = True
            self.get_logger().info('R3 ARRIVED at packing: error %.3f m' % err)

        if self.r3_arrived:
            return np.zeros(2)
        return clip_norm(self.r3_k_goal * e, self.r3_v_cruise)

    def _r3_commands(self, q3, th3, q1, q2):
        u_goal = self._r3_goal_velocity(q3, q1, q2)

        # Single obstacle: closest point on the R1-R2 segment (carried pallet).
        c_pt = self._closest_point_on_segment(q1, q2, q3)
        u3 = u_goal + self._avoidance_velocity(q3, c_pt, u_goal)

        speed, err, omega = self._heading_command(u3, th3)
        v = min(speed * max(0.0, math.cos(err)), self.v_max)

        brake = self._proximity_factor(q3, th3, c_pt)
        return v * brake, omega, brake

    # ========================================================
    # MAIN CONTROL LOOP (20 Hz)
    # ========================================================

    def control_loop(self):
        if self.shutdown_requested:
            return

        # After MISSION COMPLETE the robots are held at zero velocity. This is
        # terminal: no further control, no further status logging.
        if self.mission_complete:
            self._publish_stop()
            return

        now = self._now_sec()
        if not self._odometry_ok(now, time.monotonic()):
            self._publish_stop()
            return

        if self.t_start is None:
            self.t_start = now
            self.get_logger().info('Mission START (node clock t = %.1f s)' % now)

        q1, q2, q3 = (self.states[i][:2] for i in range(3))
        th1, th2, th3 = (self.states[i][2] for i in range(3))

        v1, w1, v2, w2, team = self._team_commands(q1, th1, q2, th2, q3)
        v3, w3, brake3 = self._r3_commands(q3, th3, q1, q2)

        self._send(0, v1, w1)
        self._send(1, v2, w2)
        self._send(2, v3, w3)

        # ---- bookkeeping for the final summary ----
        clearance = float(np.linalg.norm(q3 - self._closest_point_on_segment(q1, q2, q3)))
        d12 = float(np.linalg.norm(q1 - q2))
        self.min_clearance = min(self.min_clearance, clearance)
        self.min_d12 = min(self.min_d12, d12)
        if clearance < self.d_slow:
            self.proximity_engaged = True
        if clearance < self.collision_clearance or d12 < self.collision_clearance:
            self.collision_flag = True

        # ---- logging (throttled) ----
        self.get_logger().info(
            'team: center_err=%.2f form_err=%.2f d12=%.2f dx12=%.2f '
            'th1=%+.0f th2=%+.0f deg | R3: pos=(%.1f, %.1f) wp=%d goal_err=%.2f '
            'clearance=%.2f' % (
                team['center_err'], team['form_err'], d12, float(q1[0] - q2[0]),
                math.degrees(th1), math.degrees(th2),
                q3[0], q3[1], self.r3_wp_index,
                float(np.linalg.norm(self.r3_goal - q3)), clearance),
            throttle_duration_sec=self.log_period)

        if clearance < self.d_slow:
            self.get_logger().warn(
                'R3 proximity: clearance %.2f m (team brake %.2f, R3 brake %.2f)'
                % (clearance, team.get('brake', 1.0), brake3),
                throttle_duration_sec=1.0)

        # ---- mission completion ----
        if self.team_arrived and self.r3_arrived:
            if self.t_all_arrived is None:
                self.t_all_arrived = now
            at_rest = all(abs(v) < 0.01 and abs(w) < 0.02 for v, w in self.last_cmd)
            if not at_rest:
                self._settle_since = None
            elif self._settle_since is None:
                self._settle_since = now
            elif now - self._settle_since >= self.settle_time:
                self._finish_mission()
        else:
            self.t_all_arrived = None
            self._settle_since = None

    def _finish_mission(self):
        """Latch completion, hold the robots, print the one-time summary."""
        self.mission_complete = True
        self._publish_stop()
        self.get_logger().info(
            'MISSION COMPLETE: all robots at goal, holding zero velocity.')
        self.get_logger().info(self._summary_text())

    def _summary_text(self):
        q1, q2, q3 = (self.states[i][:2] for i in range(3))
        d12 = float(np.linalg.norm(q1 - q2))
        form_err = float(np.linalg.norm((q1 - q2) - self.delta_star))
        center_err = float(np.linalg.norm(self.team_goal - 0.5 * (q1 + q2)))
        r3_err = float(np.linalg.norm(self.r3_goal - q3))
        duration = (self.t_all_arrived - self.t_start
                    if self.t_all_arrived is not None and self.t_start is not None
                    else float('nan'))
        success = self.team_arrived and self.r3_arrived and not self.collision_flag
        yn = lambda flag: 'YES' if flag else 'no'   # noqa: E731
        bar = '=' * 62
        return '\n'.join([
            '',
            bar,
            ' MISSION SUMMARY',
            bar,
            ' Result                   : %s' % ('SUCCESS' if success else 'FAILED'),
            ' Duration (node clock)    : %.1f s' % duration,
            ' R1 final position        : (%.2f, %.2f)' % (q1[0], q1[1]),
            ' R2 final position        : (%.2f, %.2f)' % (q2[0], q2[1]),
            ' R3 final position        : (%.2f, %.2f)' % (q3[0], q3[1]),
            ' R1-R2 distance           : %.3f m   (target %.2f m)' % (d12, self.d_desired),
            ' Formation error |e_rel|  : %.3f m   (tol %.2f m)' % (form_err, self.team_tol_form),
            ' Team-center error        : %.3f m   (tol %.2f m, goal %s)' % (
                center_err, self.team_tol_center, self.team_goal.tolist()),
            ' R3 goal error            : %.3f m   (tol %.2f m, goal %s)' % (
                r3_err, self.r3_goal_tol, self.r3_goal.tolist()),
            ' Min R3-to-team clearance : %.2f m   (R3 centre to R1-R2 segment)' % self.min_clearance,
            ' Min R1-R2 distance       : %.2f m' % self.min_d12,
            ' Safety stops (odometry)  : %d' % self.safety_stops,
            ' R3 proximity limiter     : %s   (clearance < %.1f m)' % (
                yn(self.proximity_engaged), self.d_slow),
            ' Collision threshold hit  : %s   (centre distance < %.2f m)' % (
                yn(self.collision_flag), self.collision_clearance),
            bar,
        ])

    # ========================================================
    # SHUTDOWN
    # ========================================================

    def request_shutdown(self):
        self.shutdown_requested = True

    def stop_robots(self, repeats=10):
        """Publish zero velocity several times so the bridge definitely sees it."""
        try:
            for _ in range(repeats):
                self._publish_stop()
                time.sleep(0.02)
        except Exception as exc:  # context may already be invalid
            print('Could not publish final zero velocity: %s' % exc)


# ============================================================
# ENTRY POINT
# ============================================================

def main(args=None):
    # We install our own signal handlers so that the ROS context is still
    # valid when we publish the final zero-velocity commands.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)

    node = WarehouseController()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def _on_signal(signum, frame):
        node.request_shutdown()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        while rclpy.ok() and not node.shutdown_requested:
            executor.spin_once(timeout_sec=0.1)
    finally:
        node.request_shutdown()
        node.stop_robots()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
