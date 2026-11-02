import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle


# ============================================================
# FULL WAREHOUSE SIMULATION
#
# Cooperative Multi-Robot Pallet Transportation
#
# R1 + R2:
#   Cooperatively transport a full pallet from the packing
#   station to the shipping station while maintaining a
#   desired formation.
#
# R3:
#   Simultaneously transports an empty replacement pallet
#   from pallet storage to the packing station.
#
# Robot model:
#
#       q_dot_i = u_i
#
# R1/R2 controller:
#
#       u_i =
#       k_formation * u_formation_i
#       +
#       k_goal * u_goal_i
#
# R3 controller:
#
#       u_3 = k_r3 * (q3_star - q3)
#
# ============================================================


# ============================================================
# 1. SIMULATION PARAMETERS
# ============================================================

dt = 0.02
T = 14.0

# Desired distance between R1 and R2
d_star = 2.0

# Controller gains
k_formation = 1.0
k_goal = 0.5
k_r3 = 0.5

# Pallet dimensions used for visualization
pallet_length = 2.0
pallet_width = 1.2


# ============================================================
# 2. WAREHOUSE LOCATIONS
# ============================================================

# Full pallet begins here
packing_center = np.array([2.0, 4.0])

# Full pallet should be delivered here
shipping_center = np.array([12.0, 4.0])

# Empty pallet begins here
storage_center = np.array([12.0, 9.0])


# ============================================================
# 3. INITIAL ROBOT POSITIONS
# ============================================================

# R1 and R2 initially start farther apart than desired.
#
# The pallet is centered at the packing station.
#
# Initially:
#
#        R1
#
#     [PALLET]
#
#        R2
#
# They must first correct their formation while also
# beginning transportation.

q1 = np.array([2.0, 2.0])

q2 = np.array([2.0, 6.0])


# Robot 3 starts with the empty pallet at storage.

q3 = storage_center.copy()


# ============================================================
# 4. DESIRED FINAL ROBOT POSITIONS
# ============================================================

# At shipping, R1 and R2 should remain d_star apart.
#
# Shipping configuration:
#
#        R1*
#
#     [PALLET]
#
#        R2*

q1_star = np.array([
    shipping_center[0],
    shipping_center[1] - d_star / 2
])

q2_star = np.array([
    shipping_center[0],
    shipping_center[1] + d_star / 2
])


# Robot 3 should deliver the replacement pallet
# to the packing station.

q3_star = packing_center.copy()


# ============================================================
# 5. CHECK FINAL FORMATION
# ============================================================

desired_final_distance = np.linalg.norm(
    q1_star - q2_star
)

print("\nDesired final R1-R2 separation:")
print(desired_final_distance)


# ============================================================
# 6. STORAGE FOR SIMULATION RESULTS
# ============================================================

time_history = []

q1_history = []
q2_history = []
q3_history = []

full_pallet_history = []
empty_pallet_history = []

distance_history = []
formation_error_history = []

goal_error_1_history = []
goal_error_2_history = []
goal_error_3_history = []

formation_potential_history = []
goal_potential_history = []
r3_potential_history = []
total_potential_history = []


# ============================================================
# 7. FORMATION CONTROLLER
# ============================================================

def formation_controller(q1, q2, d_star):

    # Actual distance between R1 and R2
    d12 = np.linalg.norm(q1 - q2)

    # Avoid division by zero
    if d12 < 1e-8:

        return (
            np.zeros(2),
            np.zeros(2),
            d12,
            0.0,
            0.0
        )

    # --------------------------------------------------------
    # Formation error
    #
    # e_f = d12 - d_star
    # --------------------------------------------------------

    e_f = d12 - d_star


    # --------------------------------------------------------
    # Formation potential
    #
    # V_f = 1/2 * e_f^2
    # --------------------------------------------------------

    V_f = 0.5 * e_f**2


    # --------------------------------------------------------
    # Formation gradients
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Negative-gradient controller
    # --------------------------------------------------------

    u1_formation = -grad_V1

    u2_formation = -grad_V2


    return (
        u1_formation,
        u2_formation,
        d12,
        e_f,
        V_f
    )


# ============================================================
# 8. GOAL CONTROLLER FOR R1 AND R2
# ============================================================

def transport_goal_controller(
    q1,
    q2,
    q1_star,
    q2_star
):

    # Goal errors
    e_g1 = q1 - q1_star
    e_g2 = q2 - q2_star


    # Individual goal potentials
    V_g1 = 0.5 * np.linalg.norm(e_g1)**2
    V_g2 = 0.5 * np.linalg.norm(e_g2)**2


    # Team goal potential
    V_g = V_g1 + V_g2


    # Negative gradient
    u1_goal = -e_g1
    u2_goal = -e_g2


    return (
        u1_goal,
        u2_goal,
        e_g1,
        e_g2,
        V_g
    )


# ============================================================
# 9. GOAL CONTROLLER FOR ROBOT 3
# ============================================================

def robot3_controller(
    q3,
    q3_star
):

    # Goal error
    e_g3 = q3 - q3_star


    # Goal potential
    V_g3 = (
        0.5
        * np.linalg.norm(e_g3)**2
    )


    # Negative-gradient controller
    u3 = -e_g3


    return (
        u3,
        e_g3,
        V_g3
    )


# ============================================================
# 10. RUN SIMULATION
# ============================================================

num_steps = int(T / dt)


for k in range(num_steps):

    t = k * dt


    # ========================================================
    # R1 + R2 FORMATION CONTROL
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
    # R1 + R2 SHIPPING GOAL CONTROL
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
    # R3 REPLACEMENT PALLET CONTROL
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
    # COMBINE R1 AND R2 CONTROLLERS
    # ========================================================

    u1 = (
        k_formation * u1_formation
        +
        k_goal * u1_goal
    )

    u2 = (
        k_formation * u2_formation
        +
        k_goal * u2_goal
    )


    # ========================================================
    # R3 CONTROLLER
    # ========================================================

    u3 = (
        k_r3
        * u3_goal
    )


    # ========================================================
    # PALLET POSITIONS
    # ========================================================

    # Full pallet center is defined as the midpoint
    # between R1 and R2.

    full_pallet_center = (
        q1 + q2
    ) / 2.0


    # Simplified assumption:
    #
    # Robot 3 carries the replacement pallet,
    # so the empty pallet center follows R3.

    empty_pallet_center = q3.copy()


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
    # SAVE SIMULATION DATA
    # ========================================================

    time_history.append(t)

    q1_history.append(q1.copy())
    q2_history.append(q2.copy())
    q3_history.append(q3.copy())

    full_pallet_history.append(
        full_pallet_center.copy()
    )

    empty_pallet_history.append(
        empty_pallet_center.copy()
    )

    distance_history.append(d12)

    formation_error_history.append(e_f)

    goal_error_1_history.append(
        np.linalg.norm(e_g1)
    )

    goal_error_2_history.append(
        np.linalg.norm(e_g2)
    )

    goal_error_3_history.append(
        np.linalg.norm(e_g3)
    )

    formation_potential_history.append(V_f)

    goal_potential_history.append(V_g)

    r3_potential_history.append(V_g3)

    total_potential_history.append(V_total)


    # ========================================================
    # UPDATE ROBOT POSITIONS
    #
    # q(t + dt) = q(t) + u(t)*dt
    # ========================================================

    q1 = q1 + u1 * dt

    q2 = q2 + u2 * dt

    q3 = q3 + u3 * dt


# ============================================================
# 11. CONVERT DATA TO NUMPY ARRAYS
# ============================================================

time_history = np.array(time_history)

q1_history = np.array(q1_history)
q2_history = np.array(q2_history)
q3_history = np.array(q3_history)

full_pallet_history = np.array(
    full_pallet_history
)

empty_pallet_history = np.array(
    empty_pallet_history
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


# ============================================================
# 12. FINAL RESULTS
# ============================================================

final_distance = np.linalg.norm(
    q1 - q2
)


print("\n===================================")
print("FULL WAREHOUSE FINAL RESULTS")
print("===================================")


print("\nRobot 1 final position:")
print(q1)

print("Robot 1 desired position:")
print(q1_star)


print("\nRobot 2 final position:")
print(q2)

print("Robot 2 desired position:")
print(q2_star)


print("\nRobot 3 final position:")
print(q3)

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


print("\nRobot 1 final goal error:")
print(
    np.linalg.norm(q1 - q1_star)
)


print("Robot 2 final goal error:")
print(
    np.linalg.norm(q2 - q2_star)
)


print("Robot 3 final goal error:")
print(
    np.linalg.norm(q3 - q3_star)
)


# ============================================================
# 13. CREATE RESULTS DIRECTORY
# ============================================================

os.makedirs(
    "results",
    exist_ok=True
)


# ============================================================
# 14. CREATE ONE REPORT-READY RESULTS FIGURE
# ============================================================

fig_results, axes = plt.subplots(
    2,
    2,
    figsize=(14, 10)
)

fig_results.suptitle(
    "Full Warehouse Multi-Robot Simulation Results",
    fontsize=16
)


# ============================================================
# PLOT A: ROBOT TRAJECTORIES
# ============================================================

ax = axes[0, 0]


ax.plot(
    q1_history[:, 0],
    q1_history[:, 1],
    label="Robot 1"
)

ax.plot(
    q2_history[:, 0],
    q2_history[:, 1],
    label="Robot 2"
)

ax.plot(
    q3_history[:, 0],
    q3_history[:, 1],
    label="Robot 3"
)


# Start positions

ax.scatter(
    q1_history[0, 0],
    q1_history[0, 1],
    marker="o"
)

ax.scatter(
    q2_history[0, 0],
    q2_history[0, 1],
    marker="o"
)

ax.scatter(
    q3_history[0, 0],
    q3_history[0, 1],
    marker="o"
)


# Goal positions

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
# PLOT B: INTER-ROBOT DISTANCE
# ============================================================

ax = axes[0, 1]


ax.plot(
    time_history,
    distance_history,
    label="Actual R1-R2 Distance"
)

ax.axhline(
    y=d_star,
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
# PLOT C: GOAL ERRORS
# ============================================================

ax = axes[1, 0]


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
    "Distance to Goal [m]"
)

ax.grid()

ax.legend()


# ============================================================
# PLOT D: POTENTIAL FUNCTIONS
# ============================================================

ax = axes[1, 1]


ax.plot(
    time_history,
    formation_potential_history,
    label="Formation Potential"
)

ax.plot(
    time_history,
    goal_potential_history,
    label="R1/R2 Goal Potential"
)

ax.plot(
    time_history,
    r3_potential_history,
    label="R3 Goal Potential"
)

ax.plot(
    time_history,
    total_potential_history,
    label="Total Potential"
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


# Improve spacing

fig_results.tight_layout(
    rect=[0, 0, 1, 0.96]
)


# ============================================================
# 15. SAVE RESULTS FIGURE
# ============================================================

results_filename = (
    "results/full_warehouse_results.png"
)


fig_results.savefig(
    results_filename,
    dpi=300,
    bbox_inches="tight"
)


print(
    "\nSaved report figure to:"
)

print(
    results_filename
)


# Display combined results figure

plt.show()


# ============================================================
# 16. CREATE WAREHOUSE ANIMATION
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
    "Cooperative Multi-Robot Warehouse Pallet Transport"
)


ax.grid()


# ============================================================
# 17. DRAW WAREHOUSE STATIONS
# ============================================================

# Packing station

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


# Shipping station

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


# Empty pallet storage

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
# 18. ROBOT MARKERS
# ============================================================

robot1_plot, = ax.plot(
    [],
    [],
    "o",
    markersize=12,
    label="Robot 1"
)


robot2_plot, = ax.plot(
    [],
    [],
    "o",
    markersize=12,
    label="Robot 2"
)


robot3_plot, = ax.plot(
    [],
    [],
    "o",
    markersize=12,
    label="Robot 3"
)


# ============================================================
# 19. FORMATION LINE
# ============================================================

formation_line, = ax.plot(
    [],
    [],
    "--"
)


# ============================================================
# 20. FULL PALLET RECTANGLE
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


# ============================================================
# 21. EMPTY PALLET RECTANGLE
# ============================================================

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
# 22. STATUS TEXT
# ============================================================

status_text = ax.text(
    0.02,
    0.96,
    "",
    transform=ax.transAxes,
    verticalalignment="top"
)


ax.legend(
    loc="upper center"
)


# ============================================================
# 23. ANIMATION UPDATE FUNCTION
# ============================================================

def update(frame):

    # Current robot positions

    q1_current = q1_history[frame]

    q2_current = q2_history[frame]

    q3_current = q3_history[frame]


    # Current pallet centers

    full_center = (
        full_pallet_history[frame]
    )

    empty_center = (
        empty_pallet_history[frame]
    )


    # --------------------------------------------------------
    # Update robots
    # --------------------------------------------------------

    robot1_plot.set_data(
        [q1_current[0]],
        [q1_current[1]]
    )

    robot2_plot.set_data(
        [q2_current[0]],
        [q2_current[1]]
    )

    robot3_plot.set_data(
        [q3_current[0]],
        [q3_current[1]]
    )


    # --------------------------------------------------------
    # Formation line
    # --------------------------------------------------------

    formation_line.set_data(
        [
            q1_current[0],
            q2_current[0]
        ],
        [
            q1_current[1],
            q2_current[1]
        ]
    )


    # --------------------------------------------------------
    # Full pallet position
    # --------------------------------------------------------

    full_pallet_patch.set_xy(
        (
            full_center[0]
            - pallet_length / 2,

            full_center[1]
            - pallet_width / 2
        )
    )


    # --------------------------------------------------------
    # Empty pallet position
    # --------------------------------------------------------

    empty_pallet_patch.set_xy(
        (
            empty_center[0]
            - pallet_length / 2,

            empty_center[1]
            - pallet_width / 2
        )
    )


    # --------------------------------------------------------
    # Current errors
    # --------------------------------------------------------

    current_distance = (
        distance_history[frame]
    )

    current_formation_error = (
        formation_error_history[frame]
    )

    current_r3_error = (
        goal_error_3_history[frame]
    )


    # --------------------------------------------------------
    # Determine warehouse status
    # --------------------------------------------------------

    full_pallet_error = np.linalg.norm(
        full_center
        - shipping_center
    )

    if full_pallet_error < 0.1:

        full_status = "DELIVERED"

    else:

        full_status = "TRANSPORTING"


    if current_r3_error < 0.1:

        replacement_status = (
            "REPLACEMENT COMPLETE"
        )

    else:

        replacement_status = (
            "DELIVERING EMPTY PALLET"
        )


    # --------------------------------------------------------
    # Display status
    # --------------------------------------------------------

    status_text.set_text(

        f"Time: {time_history[frame]:.2f} s\n"

        f"R1-R2 Distance: "
        f"{current_distance:.2f} m\n"

        f"Formation Error: "
        f"{current_formation_error:.2f} m\n"

        f"Full Pallet: "
        f"{full_status}\n"

        f"Robot 3: "
        f"{replacement_status}"
    )


    return (
        robot1_plot,
        robot2_plot,
        robot3_plot,
        formation_line,
        full_pallet_patch,
        empty_pallet_patch,
        status_text
    )


# ============================================================
# 24. RUN ANIMATION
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