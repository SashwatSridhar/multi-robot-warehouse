import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle


# ============================================================
# DIFFERENTIAL-DRIVE WAREHOUSE SIMULATION
#
# This version keeps the SAME high-level multi-robot
# formation and goal controller from full_warehouseSim.py,
# but replaces the point-mass motion model with a
# differential-drive / unicycle model.
#
#
# HIGH-LEVEL CONTROLLER:
#
#       desired planar velocity
#
#               u_i
#                |
#                v
#
#       [u_x,i , u_y,i]
#
#
# LOW-LEVEL CONVERSION:
#
#       desired heading:
#
#       theta_d = atan2(u_y, u_x)
#
#       desired speed:
#
#       v_d = ||u||
#
#
# DIFFERENTIAL-DRIVE / UNICYCLE MODEL:
#
#       x_dot     = v cos(theta)
#
#       y_dot     = v sin(theta)
#
#       theta_dot = omega
#
#
# This is much closer to what we will implement
# later in ROS 2 + Isaac Sim.
# ============================================================


# ============================================================
# 1. SIMULATION PARAMETERS
# ============================================================

dt = 0.02
T = 20.0

# Desired separation between R1 and R2
d_star = 2.0


# ------------------------------------------------------------
# High-level controller gains
# ------------------------------------------------------------

k_formation = 1.0
k_goal = 0.5
k_r3 = 0.5


# ------------------------------------------------------------
# Heading controller gain
# ------------------------------------------------------------

k_theta = 3.0


# ------------------------------------------------------------
# Robot velocity limits
#
# These make the robots behave more realistically.
# ------------------------------------------------------------

v_max = 1.5          # maximum forward speed [m/s]

omega_max = 2.5      # maximum angular velocity [rad/s]


# ------------------------------------------------------------
# Pallet visualization dimensions
# ------------------------------------------------------------

pallet_length = 2.0
pallet_width = 1.2


# ============================================================
# 2. WAREHOUSE LOCATIONS
# ============================================================

packing_center = np.array([2.0, 4.0])

shipping_center = np.array([12.0, 4.0])

storage_center = np.array([12.0, 9.0])


# ============================================================
# 3. INITIAL ROBOT STATES
#
# Each robot now has:
#
#       [x, y, theta]
#
# theta is the robot heading in radians.
# ============================================================


# Robot 1
state1 = np.array([
    2.0,       # x
    2.0,       # y
    0.0        # theta
])


# Robot 2
state2 = np.array([
    2.0,
    6.0,
    0.0
])


# Robot 3
#
# Robot 3 begins facing roughly toward the packing station.

state3 = np.array([
    12.0,
    9.0,
    np.pi
])


# ============================================================
# 4. DESIRED FINAL POSITIONS
# ============================================================

q1_star = np.array([
    shipping_center[0],
    shipping_center[1] - d_star / 2
])


q2_star = np.array([
    shipping_center[0],
    shipping_center[1] + d_star / 2
])


q3_star = packing_center.copy()


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================


def wrap_angle(angle):
    """
    Wrap angle to [-pi, pi].

    This prevents errors such as:

        desired = -179 degrees
        current = +179 degrees

    from being interpreted as a 358-degree turn.
    """

    return (
        angle + np.pi
    ) % (
        2 * np.pi
    ) - np.pi


# ============================================================
# 6. FORMATION CONTROLLER
# ============================================================


def formation_controller(q1, q2, d_star):

    d12 = np.linalg.norm(
        q1 - q2
    )


    if d12 < 1e-8:

        return (
            np.zeros(2),
            np.zeros(2),
            d12,
            0.0,
            0.0
        )


    # Formation error

    e_f = (
        d12 - d_star
    )


    # Formation potential

    V_f = (
        0.5 * e_f**2
    )


    # Gradients

    grad_V1 = (
        e_f
        * (q1 - q2)
        / d12
    )


    grad_V2 = (
        e_f
        * (q2 - q1)
        / d12
    )


    # Negative gradient controller

    u1_formation = (
        -grad_V1
    )


    u2_formation = (
        -grad_V2
    )


    return (
        u1_formation,
        u2_formation,
        d12,
        e_f,
        V_f
    )


# ============================================================
# 7. R1 / R2 GOAL CONTROLLER
# ============================================================


def transport_goal_controller(
    q1,
    q2,
    q1_star,
    q2_star
):

    e_g1 = (
        q1 - q1_star
    )

    e_g2 = (
        q2 - q2_star
    )


    V_g1 = (
        0.5
        * np.linalg.norm(e_g1)**2
    )


    V_g2 = (
        0.5
        * np.linalg.norm(e_g2)**2
    )


    V_g = (
        V_g1 + V_g2
    )


    # Negative gradients

    u1_goal = (
        -e_g1
    )


    u2_goal = (
        -e_g2
    )


    return (
        u1_goal,
        u2_goal,
        e_g1,
        e_g2,
        V_g
    )


# ============================================================
# 8. ROBOT 3 GOAL CONTROLLER
# ============================================================


def robot3_controller(
    q3,
    q3_star
):

    e_g3 = (
        q3 - q3_star
    )


    V_g3 = (
        0.5
        * np.linalg.norm(e_g3)**2
    )


    u3 = (
        -e_g3
    )


    return (
        u3,
        e_g3,
        V_g3
    )


# ============================================================
# 9. PLANAR VELOCITY -> DIFFERENTIAL DRIVE COMMAND
# ============================================================


def planar_to_unicycle(
    u,
    theta,
    k_theta,
    v_max,
    omega_max
):
    """
    Converts the high-level planar velocity:

        u = [u_x, u_y]

    into:

        v     = forward speed
        omega = angular velocity

    for a differential-drive / unicycle robot.
    """


    # Magnitude of requested planar velocity

    speed_desired = (
        np.linalg.norm(u)
    )


    # If desired velocity is essentially zero,
    # stop the robot.

    if speed_desired < 1e-6:

        return (
            0.0,
            0.0,
            theta,
            0.0
        )


    # Desired heading

    theta_desired = np.arctan2(
        u[1],
        u[0]
    )


    # Heading error

    heading_error = wrap_angle(
        theta_desired - theta
    )


    # --------------------------------------------------------
    # Angular velocity controller
    #
    # omega = k_theta * heading error
    # --------------------------------------------------------

    omega = (
        k_theta
        * heading_error
    )


    # Limit angular velocity

    omega = np.clip(
        omega,
        -omega_max,
        omega_max
    )


    # --------------------------------------------------------
    # Forward velocity
    #
    # Reduce forward speed if the robot is facing
    # away from the desired direction.
    #
    # cos(error):
    #
    # error = 0       -> full forward speed
    #
    # error = 90 deg  -> zero forward speed
    #
    # error > 90 deg  -> clamp to zero
    # --------------------------------------------------------

    heading_factor = max(
        0.0,
        np.cos(heading_error)
    )


    v = (
        speed_desired
        * heading_factor
    )


    # Limit forward speed

    v = np.clip(
        v,
        0.0,
        v_max
    )


    return (
        v,
        omega,
        theta_desired,
        heading_error
    )


# ============================================================
# 10. DIFFERENTIAL-DRIVE / UNICYCLE UPDATE
# ============================================================


def update_robot_state(
    state,
    v,
    omega,
    dt
):

    x = state[0]
    y = state[1]
    theta = state[2]


    # --------------------------------------------------------
    # Unicycle model
    #
    # x_dot = v cos(theta)
    #
    # y_dot = v sin(theta)
    #
    # theta_dot = omega
    # --------------------------------------------------------

    x_dot = (
        v * np.cos(theta)
    )


    y_dot = (
        v * np.sin(theta)
    )


    theta_dot = (
        omega
    )


    # Euler integration

    x_new = (
        x + x_dot * dt
    )


    y_new = (
        y + y_dot * dt
    )


    theta_new = wrap_angle(
        theta
        + theta_dot * dt
    )


    return np.array([
        x_new,
        y_new,
        theta_new
    ])


# ============================================================
# 11. RESULT STORAGE
# ============================================================

time_history = []


state1_history = []
state2_history = []
state3_history = []


distance_history = []
formation_error_history = []


goal_error_1_history = []
goal_error_2_history = []
goal_error_3_history = []


formation_potential_history = []
goal_potential_history = []
r3_potential_history = []
total_potential_history = []


heading_error_1_history = []
heading_error_2_history = []
heading_error_3_history = []


v1_history = []
v2_history = []
v3_history = []


omega1_history = []
omega2_history = []
omega3_history = []


full_pallet_history = []
empty_pallet_history = []


# ============================================================
# 12. RUN SIMULATION
# ============================================================

num_steps = int(
    T / dt
)


for k in range(num_steps):

    t = (
        k * dt
    )


    # --------------------------------------------------------
    # Extract 2D positions from robot states
    # --------------------------------------------------------

    q1 = state1[:2].copy()

    q2 = state2[:2].copy()

    q3 = state3[:2].copy()


    # ========================================================
    # HIGH-LEVEL FORMATION CONTROLLER
    # ========================================================

    (
        u1_formation,
        u2_formation,
        d12,
        e_f,
        V_f
    ) = formation_controller(
        q1,
        q2,
        d_star
    )


    # ========================================================
    # HIGH-LEVEL GOAL CONTROLLER
    # ========================================================

    (
        u1_goal,
        u2_goal,
        e_g1,
        e_g2,
        V_g
    ) = transport_goal_controller(
        q1,
        q2,
        q1_star,
        q2_star
    )


    # ========================================================
    # ROBOT 3 CONTROLLER
    # ========================================================

    (
        u3_goal,
        e_g3,
        V_g3
    ) = robot3_controller(
        q3,
        q3_star
    )


    # ========================================================
    # COMBINE HIGH-LEVEL CONTROLLERS
    # ========================================================

    u1 = (
        k_formation
        * u1_formation
        +
        k_goal
        * u1_goal
    )


    u2 = (
        k_formation
        * u2_formation
        +
        k_goal
        * u2_goal
    )


    u3 = (
        k_r3
        * u3_goal
    )


    # ========================================================
    # CONVERT PLANAR VELOCITY TO DIFFERENTIAL-DRIVE COMMANDS
    # ========================================================

    (
        v1,
        omega1,
        theta1_desired,
        heading_error1
    ) = planar_to_unicycle(
        u1,
        state1[2],
        k_theta,
        v_max,
        omega_max
    )


    (
        v2,
        omega2,
        theta2_desired,
        heading_error2
    ) = planar_to_unicycle(
        u2,
        state2[2],
        k_theta,
        v_max,
        omega_max
    )


    (
        v3,
        omega3,
        theta3_desired,
        heading_error3
    ) = planar_to_unicycle(
        u3,
        state3[2],
        k_theta,
        v_max,
        omega_max
    )


    # ========================================================
    # PALLET POSITIONS
    # ========================================================

    full_pallet_center = (
        q1 + q2
    ) / 2.0


    empty_pallet_center = (
        q3.copy()
    )


    # ========================================================
    # TOTAL POTENTIAL
    # ========================================================

    V_total = (
        k_formation * V_f
        +
        k_goal * V_g
        +
        k_r3 * V_g3
    )


    # ========================================================
    # SAVE DATA
    # ========================================================

    time_history.append(t)


    state1_history.append(
        state1.copy()
    )

    state2_history.append(
        state2.copy()
    )

    state3_history.append(
        state3.copy()
    )


    distance_history.append(
        d12
    )


    formation_error_history.append(
        e_f
    )


    goal_error_1_history.append(
        np.linalg.norm(e_g1)
    )


    goal_error_2_history.append(
        np.linalg.norm(e_g2)
    )


    goal_error_3_history.append(
        np.linalg.norm(e_g3)
    )


    formation_potential_history.append(
        V_f
    )


    goal_potential_history.append(
        V_g
    )


    r3_potential_history.append(
        V_g3
    )


    total_potential_history.append(
        V_total
    )


    heading_error_1_history.append(
        heading_error1
    )


    heading_error_2_history.append(
        heading_error2
    )


    heading_error_3_history.append(
        heading_error3
    )


    v1_history.append(v1)
    v2_history.append(v2)
    v3_history.append(v3)


    omega1_history.append(
        omega1
    )

    omega2_history.append(
        omega2
    )

    omega3_history.append(
        omega3
    )


    full_pallet_history.append(
        full_pallet_center.copy()
    )


    empty_pallet_history.append(
        empty_pallet_center.copy()
    )


    # ========================================================
    # UPDATE DIFFERENTIAL-DRIVE ROBOT STATES
    # ========================================================

    state1 = update_robot_state(
        state1,
        v1,
        omega1,
        dt
    )


    state2 = update_robot_state(
        state2,
        v2,
        omega2,
        dt
    )


    state3 = update_robot_state(
        state3,
        v3,
        omega3,
        dt
    )


# ============================================================
# 13. CONVERT RESULTS TO NUMPY ARRAYS
# ============================================================

time_history = np.array(
    time_history
)


state1_history = np.array(
    state1_history
)

state2_history = np.array(
    state2_history
)

state3_history = np.array(
    state3_history
)


distance_history = np.array(
    distance_history
)

formation_error_history = np.array(
    formation_error_history
)


goal_error_1_history = np.array(
    goal_error_1_history
)

goal_error_2_history = np.array(
    goal_error_2_history
)

goal_error_3_history = np.array(
    goal_error_3_history
)


formation_potential_history = np.array(
    formation_potential_history
)

goal_potential_history = np.array(
    goal_potential_history
)

r3_potential_history = np.array(
    r3_potential_history
)

total_potential_history = np.array(
    total_potential_history
)


heading_error_1_history = np.array(
    heading_error_1_history
)

heading_error_2_history = np.array(
    heading_error_2_history
)

heading_error_3_history = np.array(
    heading_error_3_history
)


v1_history = np.array(
    v1_history
)

v2_history = np.array(
    v2_history
)

v3_history = np.array(
    v3_history
)


omega1_history = np.array(
    omega1_history
)

omega2_history = np.array(
    omega2_history
)

omega3_history = np.array(
    omega3_history
)


full_pallet_history = np.array(
    full_pallet_history
)

empty_pallet_history = np.array(
    empty_pallet_history
)


# ============================================================
# 14. FINAL RESULTS
# ============================================================

q1_final = state1[:2]

q2_final = state2[:2]

q3_final = state3[:2]


final_distance = np.linalg.norm(
    q1_final - q2_final
)


print("\n==========================================")
print("DIFFERENTIAL-DRIVE WAREHOUSE RESULTS")
print("==========================================")


print("\nRobot 1 final position:")
print(q1_final)

print("Robot 1 desired position:")
print(q1_star)


print("\nRobot 2 final position:")
print(q2_final)

print("Robot 2 desired position:")
print(q2_star)


print("\nRobot 3 final position:")
print(q3_final)

print("Robot 3 desired position:")
print(q3_star)


print("\nFinal R1-R2 distance:")
print(final_distance)


print("Desired R1-R2 distance:")
print(d_star)


print("\nFinal formation error:")
print(
    final_distance - d_star
)


print("\nRobot 1 goal error:")
print(
    np.linalg.norm(
        q1_final - q1_star
    )
)


print("Robot 2 goal error:")
print(
    np.linalg.norm(
        q2_final - q2_star
    )
)


print("Robot 3 goal error:")
print(
    np.linalg.norm(
        q3_final - q3_star
    )
)


# ============================================================
# 15. RESULTS DIRECTORY
# ============================================================

os.makedirs(
    "results",
    exist_ok=True
)


# ============================================================
# 16. REPORT-READY RESULTS DASHBOARD
# ============================================================

fig_results, axes = plt.subplots(
    2,
    3,
    figsize=(18, 10)
)


fig_results.suptitle(
    "Differential-Drive Multi-Robot Warehouse Simulation",
    fontsize=16
)


# ============================================================
# PLOT 1: TRAJECTORIES
# ============================================================

ax = axes[0, 0]


ax.plot(
    state1_history[:, 0],
    state1_history[:, 1],
    label="Robot 1"
)


ax.plot(
    state2_history[:, 0],
    state2_history[:, 1],
    label="Robot 2"
)


ax.plot(
    state3_history[:, 0],
    state3_history[:, 1],
    label="Robot 3"
)


ax.scatter(
    q1_star[0],
    q1_star[1],
    marker="x",
    s=100
)


ax.scatter(
    q2_star[0],
    q2_star[1],
    marker="x",
    s=100
)


ax.scatter(
    q3_star[0],
    q3_star[1],
    marker="x",
    s=100
)


ax.set_title(
    "Robot Trajectories"
)

ax.set_xlabel(
    "x [m]"
)

ax.set_ylabel(
    "y [m]"
)

ax.axis(
    "equal"
)

ax.grid()

ax.legend()


# ============================================================
# PLOT 2: FORMATION DISTANCE
# ============================================================

ax = axes[0, 1]


ax.plot(
    time_history,
    distance_history,
    label="Actual Distance"
)


ax.axhline(
    d_star,
    linestyle="--",
    label="Desired Distance"
)


ax.set_title(
    "R1-R2 Formation Distance"
)

ax.set_xlabel(
    "Time [s]"
)

ax.set_ylabel(
    "Distance [m]"
)

ax.grid()

ax.legend()


# ============================================================
# PLOT 3: GOAL ERRORS
# ============================================================

ax = axes[0, 2]


ax.plot(
    time_history,
    goal_error_1_history,
    label="Robot 1"
)


ax.plot(
    time_history,
    goal_error_2_history,
    label="Robot 2"
)


ax.plot(
    time_history,
    goal_error_3_history,
    label="Robot 3"
)


ax.set_title(
    "Goal Position Errors"
)

ax.set_xlabel(
    "Time [s]"
)

ax.set_ylabel(
    "Distance [m]"
)

ax.grid()

ax.legend()


# ============================================================
# PLOT 4: HEADING ERRORS
# ============================================================

ax = axes[1, 0]


ax.plot(
    time_history,
    heading_error_1_history,
    label="Robot 1"
)


ax.plot(
    time_history,
    heading_error_2_history,
    label="Robot 2"
)


ax.plot(
    time_history,
    heading_error_3_history,
    label="Robot 3"
)


ax.set_title(
    "Heading Errors"
)

ax.set_xlabel(
    "Time [s]"
)

ax.set_ylabel(
    "Heading Error [rad]"
)

ax.grid()

ax.legend()


# ============================================================
# PLOT 5: LINEAR VELOCITIES
# ============================================================

ax = axes[1, 1]


ax.plot(
    time_history,
    v1_history,
    label="Robot 1"
)


ax.plot(
    time_history,
    v2_history,
    label="Robot 2"
)


ax.plot(
    time_history,
    v3_history,
    label="Robot 3"
)


ax.set_title(
    "Forward Velocity Commands"
)

ax.set_xlabel(
    "Time [s]"
)

ax.set_ylabel(
    "v [m/s]"
)

ax.grid()

ax.legend()


# ============================================================
# PLOT 6: POTENTIALS
# ============================================================

ax = axes[1, 2]


ax.plot(
    time_history,
    formation_potential_history,
    label="Formation"
)


ax.plot(
    time_history,
    goal_potential_history,
    label="R1/R2 Goal"
)


ax.plot(
    time_history,
    r3_potential_history,
    label="R3 Goal"
)


ax.plot(
    time_history,
    total_potential_history,
    label="Total"
)


ax.set_title(
    "Potential Functions"
)

ax.set_xlabel(
    "Time [s]"
)

ax.set_ylabel(
    "Potential"
)

ax.grid()

ax.legend()


fig_results.tight_layout(
    rect=[
        0,
        0,
        1,
        0.96
    ]
)


results_filename = (
    "results/differential_drive_results.png"
)


fig_results.savefig(
    results_filename,
    dpi=300,
    bbox_inches="tight"
)


print(
    "\nSaved results figure to:"
)

print(
    results_filename
)


plt.show()


# ============================================================
# 17. ANIMATION
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 8)
)


ax.set_xlim(
    0,
    15
)

ax.set_ylim(
    0,
    11
)

ax.set_aspect(
    "equal"
)


ax.set_xlabel(
    "x [m]"
)

ax.set_ylabel(
    "y [m]"
)


ax.set_title(
    "Differential-Drive Multi-Robot Warehouse"
)


ax.grid()


# ============================================================
# WAREHOUSE STATIONS
# ============================================================

packing_box = Rectangle(
    (
        packing_center[0] - 1.3,
        packing_center[1] - 1.3
    ),
    2.6,
    2.6,
    fill=False,
    linewidth=2
)

ax.add_patch(
    packing_box
)


ax.text(
    packing_center[0],
    packing_center[1] + 1.6,
    "PACKING",
    horizontalalignment="center"
)


shipping_box = Rectangle(
    (
        shipping_center[0] - 1.3,
        shipping_center[1] - 1.3
    ),
    2.6,
    2.6,
    fill=False,
    linewidth=2
)

ax.add_patch(
    shipping_box
)


ax.text(
    shipping_center[0],
    shipping_center[1] + 1.6,
    "SHIPPING",
    horizontalalignment="center"
)


storage_box = Rectangle(
    (
        storage_center[0] - 1.3,
        storage_center[1] - 1.0
    ),
    2.6,
    2.0,
    fill=False,
    linewidth=2
)

ax.add_patch(
    storage_box
)


ax.text(
    storage_center[0],
    storage_center[1] + 1.3,
    "EMPTY PALLET STORAGE",
    horizontalalignment="center"
)


# ============================================================
# ROBOT BODY DIMENSIONS
# ============================================================

robot_length = 0.7
robot_width = 0.45


# ============================================================
# ROBOT RECTANGLES
# ============================================================

robot1_patch = Rectangle(
    (0, 0),
    robot_length,
    robot_width
)

robot2_patch = Rectangle(
    (0, 0),
    robot_length,
    robot_width
)

robot3_patch = Rectangle(
    (0, 0),
    robot_length,
    robot_width
)


ax.add_patch(
    robot1_patch
)

ax.add_patch(
    robot2_patch
)

ax.add_patch(
    robot3_patch
)


# ============================================================
# HEADING ARROWS
# ============================================================

heading1, = ax.plot(
    [],
    [],
    linewidth=2
)

heading2, = ax.plot(
    [],
    [],
    linewidth=2
)

heading3, = ax.plot(
    [],
    [],
    linewidth=2
)


# ============================================================
# PALLETS
# ============================================================

full_pallet_patch = Rectangle(
    (0, 0),
    pallet_length,
    pallet_width,
    alpha=0.5
)

ax.add_patch(
    full_pallet_patch
)


empty_pallet_patch = Rectangle(
    (0, 0),
    pallet_length,
    pallet_width,
    alpha=0.3
)

ax.add_patch(
    empty_pallet_patch
)


# ============================================================
# STATUS TEXT
# ============================================================

status_text = ax.text(
    0.02,
    0.97,
    "",
    transform=ax.transAxes,
    verticalalignment="top"
)


# ============================================================
# 18. ANIMATION UPDATE
# ============================================================


def update(frame):

    s1 = state1_history[frame]
    s2 = state2_history[frame]
    s3 = state3_history[frame]


    robots = [
        (robot1_patch, heading1, s1),
        (robot2_patch, heading2, s2),
        (robot3_patch, heading3, s3)
    ]


    # --------------------------------------------------------
    # Update each robot body and heading
    # --------------------------------------------------------

    for patch, heading_line, state in robots:

        x = state[0]
        y = state[1]
        theta = state[2]


        patch.set_xy(
            (
                x - robot_length / 2,
                y - robot_width / 2
            )
        )


        # Rectangle rotation for visualization

        patch.angle = np.degrees(
            theta
        )


        heading_length = 0.8


        heading_line.set_data(
            [
                x,
                x
                + heading_length
                * np.cos(theta)
            ],
            [
                y,
                y
                + heading_length
                * np.sin(theta)
            ]
        )


    # --------------------------------------------------------
    # Pallet locations
    # --------------------------------------------------------

    full_center = (
        full_pallet_history[frame]
    )


    empty_center = (
        empty_pallet_history[frame]
    )


    full_pallet_patch.set_xy(
        (
            full_center[0]
            - pallet_length / 2,

            full_center[1]
            - pallet_width / 2
        )
    )


    empty_pallet_patch.set_xy(
        (
            empty_center[0]
            - pallet_length / 2,

            empty_center[1]
            - pallet_width / 2
        )
    )


    # --------------------------------------------------------
    # Status
    # --------------------------------------------------------

    status_text.set_text(

        f"Time: "
        f"{time_history[frame]:.2f} s\n"

        f"R1-R2 Distance: "
        f"{distance_history[frame]:.2f} m\n"

        f"Formation Error: "
        f"{formation_error_history[frame]:.3f} m\n"

        f"R1 Heading Error: "
        f"{heading_error_1_history[frame]:.2f} rad\n"

        f"R2 Heading Error: "
        f"{heading_error_2_history[frame]:.2f} rad\n"

        f"R3 Heading Error: "
        f"{heading_error_3_history[frame]:.2f} rad"
    )


    return (
        robot1_patch,
        robot2_patch,
        robot3_patch,
        heading1,
        heading2,
        heading3,
        full_pallet_patch,
        empty_pallet_patch,
        status_text
    )


# ============================================================
# 19. RUN ANIMATION
# ============================================================

frame_skip = 5


animation = FuncAnimation(
    fig,
    update,
    frames=range(
        0,
        len(time_history),
        frame_skip
    ),
    interval=(
        dt
        * frame_skip
        * 1000
    ),
    blit=False
)


plt.show()