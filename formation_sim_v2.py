import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# ============================================================
# V2: FORMATION CONTROL + GOAL TRANSPORTATION
#
# Objective:
#   1. Robot 1 and Robot 2 maintain a desired distance d_star.
#   2. Both robots move toward desired final positions at shipping.
#
# Robot model:
#
#       q_dot_i = u_i
#
# Total controller:
#
#       u_i = u_formation_i + k_goal * u_goal_i
#
# ============================================================


# ============================================================
# 1. SIMULATION PARAMETERS
# ============================================================

dt = 0.02                  # Simulation time step [s]
T = 12.0                   # Total simulation time [s]

d_star = 2.0               # Desired robot separation [m]

k_formation = 1.0          # Formation controller gain
k_goal = 0.5               # Goal controller gain


# ============================================================
# 2. INITIAL ROBOT POSITIONS
# ============================================================

q1 = np.array([0.0, 0.0])
q2 = np.array([6.0, 0.0])


# ============================================================
# 3. DESIRED SHIPPING POSITIONS
# ============================================================

# Desired final position of Robot 1
q1_star = np.array([10.0, 0.0])

# Desired final position of Robot 2
q2_star = np.array([12.0, 0.0])


# Check that desired final positions satisfy formation distance
desired_final_distance = np.linalg.norm(q1_star - q2_star)

print("\nDesired final robot separation:")
print(desired_final_distance)


# ============================================================
# 4. STORAGE FOR SIMULATION RESULTS
# ============================================================

time_history = []

q1_history = []
q2_history = []

distance_history = []

formation_error_history = []

formation_potential_history = []

goal_error_1_history = []
goal_error_2_history = []

goal_potential_history = []

total_potential_history = []


# ============================================================
# 5. FORMATION CONTROLLER
# ============================================================

def formation_controller(q1, q2, d_star):

    # --------------------------------------------------------
    # Actual distance between Robot 1 and Robot 2
    #
    # d12 = ||q1 - q2||
    # --------------------------------------------------------

    d12 = np.linalg.norm(q1 - q2)


    # Avoid division by zero if both robots occupy
    # exactly the same position
    if d12 < 1e-8:

        u1_formation = np.zeros(2)
        u2_formation = np.zeros(2)

        return (
            u1_formation,
            u2_formation,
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
    # Gradient with respect to Robot 1
    #
    # grad_q1(V_f)
    #
    # = e_f * (q1 - q2)/d12
    # --------------------------------------------------------

    grad_V1 = (
        e_f
        * (q1 - q2)
        / d12
    )


    # --------------------------------------------------------
    # Gradient with respect to Robot 2
    #
    # grad_q2(V_f)
    #
    # = e_f * (q2 - q1)/d12
    # --------------------------------------------------------

    grad_V2 = (
        e_f
        * (q2 - q1)
        / d12
    )


    # --------------------------------------------------------
    # Negative-gradient formation controller
    #
    # u_i,f = -grad_qi(V_f)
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
# 6. GOAL CONTROLLER
# ============================================================

def goal_controller(q1, q2, q1_star, q2_star):

    # --------------------------------------------------------
    # Goal errors
    #
    # e_g1 = q1 - q1_star
    #
    # e_g2 = q2 - q2_star
    # --------------------------------------------------------

    e_g1 = q1 - q1_star

    e_g2 = q2 - q2_star


    # --------------------------------------------------------
    # Goal potential
    #
    # V_g =
    #
    # 1/2 ||q1 - q1_star||^2
    #
    # +
    #
    # 1/2 ||q2 - q2_star||^2
    # --------------------------------------------------------

    V_g1 = 0.5 * np.linalg.norm(e_g1)**2

    V_g2 = 0.5 * np.linalg.norm(e_g2)**2

    V_g = V_g1 + V_g2


    # --------------------------------------------------------
    # Gradient of goal potential
    #
    # grad_q1(V_g) = q1 - q1_star
    #
    # grad_q2(V_g) = q2 - q2_star
    # --------------------------------------------------------

    grad_goal_1 = e_g1

    grad_goal_2 = e_g2


    # --------------------------------------------------------
    # Negative-gradient goal controller
    #
    # u_i,g = -grad_qi(V_g)
    #
    # which is equivalent to:
    #
    # u_i,g = q_i_star - q_i
    # --------------------------------------------------------

    u1_goal = -grad_goal_1

    u2_goal = -grad_goal_2


    return (
        u1_goal,
        u2_goal,
        e_g1,
        e_g2,
        V_g
    )


# ============================================================
# 7. RUN SIMULATION
# ============================================================

num_steps = int(T / dt)


for k in range(num_steps):

    t = k * dt


    # ========================================================
    # FORMATION CONTROL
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
    # GOAL CONTROL
    # ========================================================

    (
        u1_goal,
        u2_goal,
        e_g1,
        e_g2,
        V_g
    ) = goal_controller(
        q1,
        q2,
        q1_star,
        q2_star
    )


    # ========================================================
    # COMBINE CONTROLLERS
    #
    # u_i =
    #
    # k_formation * u_i,formation
    #
    # +
    #
    # k_goal * u_i,goal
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
    # TOTAL POTENTIAL
    #
    # V = k_formation * V_f
    #     +
    #     k_goal * V_g
    # ========================================================

    V_total = (
        k_formation * V_f
        +
        k_goal * V_g
    )


    # ========================================================
    # SAVE SIMULATION DATA
    # ========================================================

    time_history.append(t)

    q1_history.append(q1.copy())

    q2_history.append(q2.copy())

    distance_history.append(d12)

    formation_error_history.append(e_f)

    formation_potential_history.append(V_f)

    goal_error_1_history.append(
        np.linalg.norm(e_g1)
    )

    goal_error_2_history.append(
        np.linalg.norm(e_g2)
    )

    goal_potential_history.append(V_g)

    total_potential_history.append(V_total)


    # ========================================================
    # UPDATE ROBOT POSITIONS
    #
    # Single-integrator model:
    #
    # q_dot_i = u_i
    #
    # Numerical approximation:
    #
    # q_i(t + dt)
    #
    # =
    #
    # q_i(t) + u_i(t) * dt
    # ========================================================

    q1 = q1 + u1 * dt

    q2 = q2 + u2 * dt


# ============================================================
# 8. CONVERT HISTORY TO NUMPY ARRAYS
# ============================================================

time_history = np.array(time_history)

q1_history = np.array(q1_history)

q2_history = np.array(q2_history)

distance_history = np.array(distance_history)

formation_error_history = np.array(
    formation_error_history
)

formation_potential_history = np.array(
    formation_potential_history
)

goal_error_1_history = np.array(
    goal_error_1_history
)

goal_error_2_history = np.array(
    goal_error_2_history
)

goal_potential_history = np.array(
    goal_potential_history
)

total_potential_history = np.array(
    total_potential_history
)


# ============================================================
# 9. PRINT FINAL RESULTS
# ============================================================

print("\n--- V2 FINAL RESULTS ---")


print("\nRobot 1 final position:")
print(q1)

print("Robot 1 desired position:")
print(q1_star)


print("\nRobot 2 final position:")
print(q2)

print("Robot 2 desired position:")
print(q2_star)


final_distance = np.linalg.norm(q1 - q2)


print("\nFinal robot distance:")
print(final_distance)


print("Desired robot distance:")
print(d_star)


print("\nFinal formation error:")
print(final_distance - d_star)


print("\nRobot 1 final goal error:")
print(
    np.linalg.norm(q1 - q1_star)
)


print("Robot 2 final goal error:")
print(
    np.linalg.norm(q2 - q2_star)
)


# ============================================================
# 10. PLOT ROBOT TRAJECTORIES
# ============================================================

plt.figure()

plt.plot(
    q1_history[:, 0],
    q1_history[:, 1],
    label="Robot 1"
)

plt.plot(
    q2_history[:, 0],
    q2_history[:, 1],
    label="Robot 2"
)

plt.scatter(
    q1_star[0],
    q1_star[1],
    marker="x",
    s=100,
    label="R1 Goal"
)

plt.scatter(
    q2_star[0],
    q2_star[1],
    marker="x",
    s=100,
    label="R2 Goal"
)

plt.xlabel("x [m]")
plt.ylabel("y [m]")

plt.title(
    "Robot Trajectories"
)

plt.axis("equal")

plt.grid()

plt.legend()

plt.show()


# ============================================================
# 11. PLOT INTER-ROBOT DISTANCE
# ============================================================

plt.figure()

plt.plot(
    time_history,
    distance_history,
    label="Actual Distance"
)

plt.axhline(
    y=d_star,
    linestyle="--",
    label="Desired Distance"
)

plt.xlabel("Time [s]")
plt.ylabel("Distance [m]")

plt.title(
    "Inter-Robot Distance vs Time"
)

plt.grid()

plt.legend()

plt.show()


# ============================================================
# 12. PLOT FORMATION ERROR
# ============================================================

plt.figure()

plt.plot(
    time_history,
    formation_error_history
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Time [s]")
plt.ylabel("Formation Error [m]")

plt.title(
    "Formation Error vs Time"
)

plt.grid()

plt.show()


# ============================================================
# 13. PLOT GOAL ERRORS
# ============================================================

plt.figure()

plt.plot(
    time_history,
    goal_error_1_history,
    label="Robot 1"
)

plt.plot(
    time_history,
    goal_error_2_history,
    label="Robot 2"
)

plt.xlabel("Time [s]")
plt.ylabel("Distance to Goal [m]")

plt.title(
    "Goal Position Error vs Time"
)

plt.grid()

plt.legend()

plt.show()


# ============================================================
# 14. PLOT POTENTIALS
# ============================================================

plt.figure()

plt.plot(
    time_history,
    formation_potential_history,
    label="Formation Potential"
)

plt.plot(
    time_history,
    goal_potential_history,
    label="Goal Potential"
)

plt.plot(
    time_history,
    total_potential_history,
    label="Total Potential"
)

plt.xlabel("Time [s]")
plt.ylabel("Potential")

plt.title(
    "Potential Functions vs Time"
)

plt.grid()

plt.legend()

plt.show()


# ============================================================
# 15. ANIMATE ROBOTS
# ============================================================

fig, ax = plt.subplots()


ax.set_xlim(-1, 14)

ax.set_ylim(-3, 3)

ax.set_aspect("equal")


ax.set_xlabel("x [m]")

ax.set_ylabel("y [m]")


ax.set_title(
    "V2: Formation Control + Goal Transportation"
)


ax.grid()


# ------------------------------------------------------------
# Draw desired shipping locations
# ------------------------------------------------------------

ax.plot(
    q1_star[0],
    q1_star[1],
    "x",
    markersize=12,
    label="R1 Goal"
)

ax.plot(
    q2_star[0],
    q2_star[1],
    "x",
    markersize=12,
    label="R2 Goal"
)


# ------------------------------------------------------------
# Robot markers
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Formation line
# ------------------------------------------------------------

formation_line, = ax.plot(
    [],
    [],
    "--"
)


# ------------------------------------------------------------
# Display current simulation information
# ------------------------------------------------------------

info_text = ax.text(
    0.03,
    0.90,
    "",
    transform=ax.transAxes
)


ax.legend()


# ============================================================
# 16. ANIMATION UPDATE FUNCTION
# ============================================================

def update(frame):

    q1_current = q1_history[frame]

    q2_current = q2_history[frame]


    # Robot 1 position
    robot1_plot.set_data(
        [q1_current[0]],
        [q1_current[1]]
    )


    # Robot 2 position
    robot2_plot.set_data(
        [q2_current[0]],
        [q2_current[1]]
    )


    # Line between robots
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


    # Current values
    current_distance = distance_history[frame]

    current_error = formation_error_history[frame]


    info_text.set_text(
        f"Time = {time_history[frame]:.2f} s\n"
        f"Distance = {current_distance:.2f} m\n"
        f"Formation Error = {current_error:.2f} m"
    )


    return (
        robot1_plot,
        robot2_plot,
        formation_line,
        info_text
    )


# Skip frames to keep animation smooth
frame_skip = 5


animation = FuncAnimation(
    fig,
    update,
    frames=range(
        0,
        len(time_history),
        frame_skip
    ),
    interval=dt * frame_skip * 1000,
    blit=False
)


plt.show()