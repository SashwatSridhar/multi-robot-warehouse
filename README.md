# Multi-Robot Warehouse Pallet Transfer (ROS 2 Jazzy, Gazebo Harmonic)

Three differential-drive robots, one warehouse, one launch command.

* **R1 + R2** form a cooperative transport team. They hold a rigid 2.0 m formation around a **full pallet** and carry it from the packing/pickup zone to the shipping zone.
* **R3** starts in the pallet-storage/replenishment zone with an **empty pallet**, drives a waypoint route around the transport corridor and delivers the pallet to the packing zone, with a collision-avoidance safety layer between R3 and the R1/R2 team.

```bash
ros2 launch warehouse_simulation warehouse_demo.launch.py
```

> **Transport model.** The pallets are visual props that Gazebo moves with its `set_pose` service, computed from the robots' odometry (*coordination-level transport*). There is **no grasping, contact or load physics**: the pallets have no collision geometry, are not weighed by the robots and cannot block them. See [Pallet transport](#pallet-transport).

---

## 1. What happens in a run

| Time (approx.) | Event |
|---|---|
| 0 s | Gazebo opens the warehouse: blue packing zone, green shipping zone, orange replenishment zone, racking along three walls, dock doors on the east wall. The full pallet (with 12 cartons) sits at the packing zone, the empty pallet sits in the replenishment zone. |
| ~5 to 15 s | Launch waits until Gazebo is up, starts the bridge, spawns R1 `(2,2)`, R2 `(2,6)`, R3 `(12,9)` (facing west). Controller and pallet node start 4 s later. |
| +0 s | `Mission START`, `Pallets attached`. R1 and R2 are 4 m apart and start closing to 2.0 m while moving east; the full pallet follows their centre. R3 drives west along `y = 9` with the empty pallet 0.14 m in front of its caster wheel. |
| +4 s | R1/R2 formation acquired (R1-R2 distance 2.0 m). |
| +10 s | R1 and R2 are past `x = 4.5`: R3's final approach into the packing zone is released. |
| +19 s | `R3 reached waypoint 1/1 [3.0, 9.0]`, R3 turns south toward `(2, 4)`. |
| +32 s | `R1/R2 ARRIVED at shipping`, `R3 ARRIVED at packing`. |
| +33 s | `FULL pallet DELIVERED`, `EMPTY pallet DELIVERED`: both pallets are released and never touched again. |
| +33 s | `MISSION COMPLETE` and the **mission summary** table. Robots hold zero velocity, nothing else is logged. |

The times come from the offline closed-loop simulation of the controller; the earlier Gazebo run of the same controller took about 38 s. Ctrl-C at any time makes the controller publish zero velocity before exiting.

---

## 2. Architecture

```
                    warehouse_demo.launch.py
                               |
   +---------------------------+-----------------------------+
   |                           |                             |
 Gazebo Sim 8 (gz-sim)    ros_gz_bridge               ros_gz_sim create x3
 worlds/warehouse.sdf     config/bridge.yaml          URDFs at the poses of
  floor, walls, zones,    /robotN/cmd_vel  ROS->GZ    robotN_odom_origin
  racks, stock pallets,   /robotN/odom     GZ->ROS    (controller.yaml)
  pallet_full,            /clock           GZ->ROS
  pallet_empty
        ^                         |
        | set_pose_vector         v
        |              +-------------------------+
        |              |  warehouse_controller   |  /robotN/odom -> /robotN/cmd_vel
        |              |  (controller_node.py)   |  20 Hz, use_sim_time
        |              +-------------------------+
        |                         |  (no direct link; both read odometry)
 +--------------------+           v
 |  pallet_transport  |  /robotN/odom -> pallet poses -> Gazebo set_pose
 | (pallet_transport_ |  30 Hz, use_sim_time, delivery latch
 |       node.py)     |
 +--------------------+
```

* `controller_node` is the proven controller (rigid vector formation error, shared heading gate, team brake, waypoint route, closest-point-on-segment obstacle, latched swirl direction, arrival latches with hysteresis). It does not know the pallets exist.
* `pallet_transport_node` only reads odometry and writes pallet poses.
* Topics are fixed: `/robot{1,2,3}/odom` and `/robot{1,2,3}/cmd_vel`.

### Frames
Each robot's odometry starts at `(0, 0)` in its own odom frame. `world = origin + R(yaw0) * p_odom` with `robotN_odom_origin = [x, y, yaw]`. These three lines in `warehouse_controller/config/controller.yaml` are the **single source of truth**: the launch file reads them to spawn the robots, and both nodes use them for the transform.

---

## 3. Repository layout

```
multi-robot-warehouse/
├── README.md
├── Simulations/                      offline Python simulations (matplotlib)
├── results/                          figures for the report
└── ros2_ws/src/
    ├── warehouse_controller/         ament_python
    │   ├── config/controller.yaml    all parameters + odom origins
    │   └── warehouse_controller/
    │       ├── controller_node.py
    │       └── pallet_transport_node.py
    └── warehouse_simulation/         ament_cmake
        ├── launch/warehouse_demo.launch.py
        ├── worlds/warehouse.sdf
        ├── models/{empty_pallet,full_pallet,warehouse_rack}/
        ├── config/bridge.yaml
        ├── urdf/robot{1,2,3}.urdf
        └── meshes/
```

`models/euro_pallet` (the downloaded mesh) is kept but unused, see [Limitations](#8-limitations).

---

## 4. Requirements, build, run

Target environment: Ubuntu 24.04 (WSL2), ROS 2 Jazzy, Gazebo Sim 8.15 (Harmonic), Python 3.12.

```bash
sudo apt install ros-jazzy-ros-gz python3-gz-transport13 python3-gz-msgs10 python3-yaml

cd ~/projects/multi-robot-warehouse/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash

ros2 launch warehouse_simulation warehouse_demo.launch.py
```

Launch arguments:

| Argument | Default | Meaning |
|---|---|---|
| `gui` | `true` | `false` runs the Gazebo server headless |
| `controller` | `true` | `false` starts only world, robots and bridge |
| `pallet_backend` | `gz` | `gz`: Python gz-transport bindings. `ros`: ROS service bridge (fallback) |
| `camera_overview` | `true` | best-effort move of the GUI camera to an overview pose |

---

## 5. Configuration

Everything tunable is in `warehouse_controller/config/controller.yaml` (floats must have a decimal point). Highlights:

| Parameter | Value | Note |
|---|---|---|
| `robotN_odom_origin` | R1 `[2,2,0]`, R2 `[2,6,0]`, R3 `[12,9,3.14159]` | spawn pose = odom origin |
| `team_goal` | `[12, 4]` | R1 ends at `[12,3]`, R2 at `[12,5]` |
| `r3_waypoints` / `r3_goal` | `[3, 9]` / `[2, 4]` | |
| `odom_timeout` | 1.5 s | measured on the **node clock (simulation time)** |
| `odom_wall_timeout` | 10 s | wall-clock backstop if `/clock` is missing |
| `empty_offset` | `[0.80, 0]` | empty pallet centre ahead of R3's wheel axle (robot front 0.26 m + 0.14 m gap + 0.40 m half pallet) |
| `markers` | `true` | cosmetic coloured discs and name flags on R1 (red), R2 (purple), R3 (magenta) plus FULL / EMPTY name boards |

The control maths (rigid vector formation potential, unicycle conversion, avoidance) is documented at the top of `controller_node.py`.

---

## 6. Pallet transport

* **Models.** `full_pallet` (Euro pallet 1.2 x 0.8 x 0.144 m plus 12 cartons, 0.744 m tall) and `empty_pallet` are built from box primitives with the origin at the bottom centre and the long axis along local X. They have **no collision** and `gravity=false`; they exist only as visuals whose pose is commanded.
* **Full pallet.** Pose = midpoint of R1 and R2; yaw = direction of the R1->R2 line rotated by -90 deg, so the pallet sits between the two robots with its long side along the direction of travel. Starts at `(2, 4)`, ends at the team centre near `(12, 4)`.
* **Empty pallet.** Held 0.14 m in front of R3's caster along its heading with the long axis across the heading, as if R3 pushed it. It ends in the packing zone about 0.85 m from R3's goal `(2, 4)` (R3 stops at `(2, 4)`, the pallet is in front of it).
* **Mechanism.** Every cycle (30 Hz) one `gz.msgs.Pose_V` request is sent to `/world/warehouse/set_pose_vector` (Gazebo's `UserCommands` system). If the `Pose_V` message is unavailable it falls back to `/world/warehouse/set_pose` per pallet. With `pallet_backend:=ros` the same service is reached through `ros_gz_bridge` as `ros_gz_interfaces/srv/SetEntityPose`.
* **Delivery latch.** A pallet is delivered when its carrier reference point (R1/R2 centre or R3) is within 0.30 m of its target **and** moved less than 0.03 m during the last 1.0 s. The final pose is then sent 5 more times and the pallet is never commanded again.
* **Why teleporting and not joints.** A fixed joint or physical grasp would need contact tuning, mass and friction choices, and tipping or jitter could break the demo. A pose-following prop is deterministic and keeps the controller's robot dynamics identical to the runs that already worked.

---

## 7. Verification

Before the first full run, check the mechanism alone:

```bash
ros2 launch warehouse_simulation warehouse_demo.launch.py controller:=false
# new terminal:
gz service -s /world/warehouse/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean \
  --timeout 2000 --req 'name: "pallet_full" position: {x: 6.0, y: 4.0, z: 0.008}'
# expected: data: true, and the full pallet jumps to x = 6 in the GUI
```

The exact call the node uses:

```bash
python3 - <<'EOF'
from gz.transport13 import Node
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.boolean_pb2 import Boolean
n = Node(); req = Pose_V(); p = req.pose.add()
p.name = "pallet_full"; p.position.x = 2.0; p.position.y = 4.0; p.position.z = 0.008; p.orientation.w = 1.0
print(n.request("/world/warehouse/set_pose_vector", req, Pose_V, Boolean, 1000))
EOF
# expected: (True, data: true)
```

During a full run:

```bash
ros2 node list                                     # /gz_bridge /warehouse_controller /pallet_transport
ros2 topic hz /robot1/odom                         # about 44 Hz
ros2 topic echo /robot3/cmd_vel --once
gz topic -e -t /world/warehouse/pose/info -n 1 | grep -A9 'name: "pallet_'
```

World file check. `gz sdf -k` is a standalone sdformat tool: it ignores `GZ_SIM_RESOURCE_PATH` and resolves `model://` only through `SDF_PATH`. The most reliable check is to let Gazebo itself load the world headless for a few iterations (this is the same resolver the launch file uses):

```bash
S=$(ros2 pkg prefix warehouse_simulation)/share/warehouse_simulation
export GZ_SIM_RESOURCE_PATH=$S/models:$(dirname $S)
gz sim -s -r --iterations 200 -v 3 $S/worlds/warehouse.sdf 2>&1 | grep -iE "error|unable|warn" || echo "world loaded cleanly"
```

Optional syntax-only check with sdformat: `SDF_PATH=$S/models gz sdf -k $S/worlds/warehouse.sdf` (expect `Valid.`).

### Expected final output
`MISSION COMPLETE` followed by the mission summary: result, duration, final R1/R2/R3 positions, R1-R2 distance (about 2.00 m), formation error (< 0.12 m), team-centre error (< 0.10 m), R3 goal error (< 0.12 m), minimum R3-to-team clearance (about 4 m), number of safety stops, whether the R3 proximity limiter engaged, and whether the collision threshold (0.7 m centre distance) was breached. The pallet node then prints its own summary (final pallet positions). After that, no periodic output.

---

## 8. Limitations

* Pallets are teleported props; no grasp, load or contact physics, and no pallet collisions. The robots' behaviour is unaffected by the pallets.
* The supplied `euro_pallet` mesh is not used: its unit is metres but the model's scale and the DAE node transforms leave the mesh origin at an unverified offset (raw extents 7.95 x 12 x 1.44 become 0.795 x 1.2 x 0.144 m at scale 0.1, a correct Euro pallet, but the origin is a corner). Box-primitive pallets have a known origin and cannot be mispositioned.
* Odometry has no noise, so odometry-based coordinates are exact; real robots would need localisation.
* The robots are small (about 0.33 x 0.32 m, measured from the URDF). `empty_offset` and the pallet geometry are sized for that; a different robot needs a different `empty_offset`.
* The R3 final yaw is not controlled; the empty pallet ends tilted by about 14 deg, inside the packing zone.
* The Gazebo, ROS and bridge integration has not been executed by the author of this code (see the verification section); the controller logic and pallet logic were tested offline with a mock harness.

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Robots appear without meshes / `Unable to find file with URI [package://warehouse_simulation/...]` | the launch sets `GZ_SIM_RESOURCE_PATH`; if you start Gazebo by hand, export `<install>/share:<install>/share/warehouse_simulation/models` yourself |
| `Unable to find uri[model://empty_pallet]` | same: the `models` directory is missing from `GZ_SIM_RESOURCE_PATH` |
| Pallet node: `gz Python bindings not importable` | `sudo apt install python3-gz-transport13 python3-gz-msgs10`, or `pallet_backend:=ros`. Do not run inside a Python venv or conda environment. |
| Pallets do not move, log says `set_pose failed ... times` | run the two verification calls above; if the `gz service` call works but Python does not, use `pallet_backend:=ros` |
| `Waiting for odometry from: ...` forever | robots not spawned: check the spawn logs, `ros2 topic list | grep odom` |
| Robot starts in the wrong place | `robotN_odom_origin` in `controller.yaml` (the launch spawns from it); rebuild only if you do not use `--symlink-install` |
| `Stale odometry` warning | now judged in simulation time; a repeated warning means odometry really stopped while `/clock` kept running |
| Overview camera not applied | best effort (`/gui/move_to/pose`); use `camera_overview:=false` and orbit manually |
| Gazebo takes very long and robots never spawn | the launch waits up to 2 min for the world; then it shuts down with an error |
