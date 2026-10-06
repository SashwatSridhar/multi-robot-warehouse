import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# ============================================================
# 1. SIMULATION PARAMETERS
# ============================================================

dt = 0.02               # Simulation time step [seconds]
T = 8.0                 # Total simulation time [seconds]
d_star = 2.0            # Desired distance between robots [m]

# Initial robot positions
q1 = np.array([0.0, 0.0])
q2 = np.array([6.0, 0.0])


# ============================================================
# 2. STORAGE FOR RESULTS
# ============================================================

time_history = []
q1_history = []
q2_history = []
distance_history = []
error_history = []
potential_history = []


# ============================================================
# 3. FORMATION CONTROLLER
# ============================================================

def formation_controller(q1, q2, d_star):

    # Actual distance between Robot 1 and Robot 2
    d12 = np.linalg.norm(q1 - q2)

    # Avoid division by zero if robots are at same position
    if d12 < 1e-8:
        return np.zeros(2), np.zeros(2), d12, 0.0, 0.0

    # Formation error
    e_f = d12 - d_star

    # Formation potential
    V_f = 0.5 * e_f**2

    # Gradient of formation potential with respect to q1
    grad_V1 = e_f * (q1 - q2) / d12

    # Gradient of formation potential with respect to q2
    grad_V2 = e_f * (q2 - q1) / d12

    # Negative-gradient controller
    u1 = -grad_V1
    u2 = -grad_V2

    return u1, u2, d12, e_f, V_f


# ============================================================
# 4. RUN SIMULATION
# ============================================================

num_steps = int(T / dt)

for k in range(num_steps):

    t = k * dt

    # Calculate robot velocity commands
    u1, u2, d12, e_f, V_f = formation_controller(
        q1,
        q2,
        d_star
    )

    # Save current data
    time_history.append(t)
    q1_history.append(q1.copy())
    q2_history.append(q2.copy())
    distance_history.append(d12)
    error_history.append(e_f)
    potential_history.append(V_f)

    # Update robot positions
    #
    # q(t + dt) = q(t) + u(t)*dt
    #
    # Remember:
    # q_dot = u
    #
    q1 = q1 + u1 * dt
    q2 = q2 + u2 * dt


# Convert lists into NumPy arrays
time_history = np.array(time_history)
q1_history = np.array(q1_history)
q2_history = np.array(q2_history)
distance_history = np.array(distance_history)
error_history = np.array(error_history)
potential_history = np.array(potential_history)


# ============================================================
# 5. PRINT FINAL RESULTS
# ============================================================

print("\n--- FINAL RESULTS ---")

print("Robot 1 final position:")
print(q1)

print("\nRobot 2 final position:")
print(q2)

final_distance = np.linalg.norm(q1 - q2)

print("\nFinal robot distance:")
print(final_distance)

print("\nDesired robot distance:")
print(d_star)

print("\nFinal formation error:")
print(final_distance - d_star)


# ============================================================
# 6. PLOT FORMATION ERROR
# ============================================================

plt.figure()

plt.plot(
    time_history,
    error_history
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
# 7. PLOT FORMATION POTENTIAL
# ============================================================

plt.figure()

plt.plot(
    time_history,
    potential_history
)

plt.xlabel("Time [s]")
plt.ylabel("Formation Potential")

plt.title(
    "Formation Potential vs Time"
)

plt.grid()

plt.show()


# ============================================================
# 8. PLOT DISTANCE BETWEEN ROBOTS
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

plt.legend()
plt.grid()

plt.show()


# ============================================================
# 9. ANIMATE THE ROBOTS
# ============================================================

fig, ax = plt.subplots()

ax.set_xlim(-1, 7)
ax.set_ylim(-3, 3)

ax.set_aspect("equal")

ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")

ax.set_title(
    "Two-Robot Formation Control"
)

ax.grid()


# Robot markers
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


# Line connecting the robots
formation_line, = ax.plot(
    [],
    [],
    "--"
)


# Text showing current distance
distance_text = ax.text(
    0.05,
    0.90,
    "",
    transform=ax.transAxes
)


ax.legend()


def update(frame):

    q1_current = q1_history[frame]
    q2_current = q2_history[frame]

    robot1_plot.set_data(
        [q1_current[0]],
        [q1_current[1]]
    )

    robot2_plot.set_data(
        [q2_current[0]],
        [q2_current[1]]
    )

    formation_line.set_data(
        [q1_current[0], q2_current[0]],
        [q1_current[1], q2_current[1]]
    )

    current_distance = distance_history[frame]

    distance_text.set_text(
        f"Distance = {current_distance:.2f} m\n"
        f"Desired = {d_star:.2f} m"
    )

    return (
        robot1_plot,
        robot2_plot,
        formation_line,
        distance_text
    )


# Skip some frames so animation plays at a reasonable speed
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