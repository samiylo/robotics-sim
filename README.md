# Humanoid Robot Reinforcement Learning (`MuJoCo` + `Stable-Baselines3`)

A local reinforcement learning simulation and web studio for training a 22-DOF humanoid robot to **stand** (with push recovery) and **walk** (omnidirectional velocity tracking with phase-gated gait dynamics) using Proximal Policy Optimization (PPO) in MuJoCo.

---

## Project Structure

* **`robot.xml`** — MuJoCo MJCF model defining the 22-DOF humanoid skeleton, rigid bodies, inertia, sole contact geoms, and position actuators.
* **`env.py`** — Custom `gymnasium.Env` (`HumanoidEnv`) implementing physics stepping, PD gain scaling, 87-dimensional observations, domain randomization, curriculum shoves, and reward shaping.
* **`train.py`** — Parallelized PPO training script (`SubprocVecEnv` + `VecNormalize`) supporting fresh runs, checkpoint resuming, curriculum transfer (`--resume stand`), and CSV progress logging.
* **`ui.py`** — Multi-threaded local HTTP server (`http://localhost:8000`) streaming simulation state, reward breakdowns, and training metrics while handling keyboard/waypoint teleoperation.
* **`ui.html`** — Interactive 3-pane 3D canvas visualizer with real-time reward bars, live training charts, camera presets, and click-to-walk floor navigation.

---

## Quick Start

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

```bash
# 2. Train standing balance from scratch
python train.py --task stand --fresh

# 3. Transfer learned balance into walking
python train.py --task walk --resume stand

# 4. Launch the interactive web studio
python ui.py
```

---

## Global Control & Simulation Constants (`env.py`)

| Variable | Value | Description |
| :--- | :--- | :--- |
| `BENT` | `{"hip_pitch": -0.2, "knee": 0.4, "ankle_pitch": -0.2, "elbow": -0.3}` | Default resting joint angles (rad). Slightly bent knees and hips lower the Center of Mass (CoM) and prevent singular knee-lock during initialization. |
| `KP_SCALE` | `1.00` | Proportional gain multiplier applied to non-ankle position actuators (`waist`, `shoulder`, `elbow`, `hip`, `knee`). |
| `KD_SCALE` | `1.15` | Passive joint damping (`dof_damping`) multiplier for non-ankle joints to suppress high-frequency oscillation without adding actuator phase lag. |
| `ANKLE_KP_SCALE` | `0.90` | Proportional gain multiplier for `left_ankle_*` and `right_ankle_*`, keeping ankles firm enough for static balance while allowing slight compliance on footstrike. |
| `ANKLE_KD_SCALE` | `1.20` | Passive joint damping multiplier for ankle joints to cushion heel-to-toe roll. |
| `GAIT_FREQ` | `1.15` | Target walking step frequency in Hz (`1.15` full gait cycles per second). |
| `ACTION_SCALE` | `0.85` | Maximum angular offset (in radians, `±0.85 rad`) added to `home` joint targets from normalized policy actions `[-1, 1]`. |
| `alpha` *(in `step`)* | `0.85` (`stand`) / `0.70` (`walk`) | Exponential low-pass filter smoothing factor (`filtered = alpha * action + (1 - alpha) * last`) reducing high-frequency motor chatter. |

---

## Robot Morphology & Actuator Gains (`robot.xml`)

The model consists of **22 actuated degrees of freedom** driven by MuJoCo `<position>` servos (`timestep = 0.005 s`, 200 Hz physics; 4 substeps per 50 Hz policy step):

| Joint Group | Joints | `kp` (N·m/rad) | `kv` (N·m·s/rad) | Force Range (N·m) |
| :--- | :--- | :---: | :---: | :---: |
| **Waist** | `waist_yaw`, `waist_pitch` | `300` | `15` | `±150` |
| **Arms** | `shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`, `elbow` (L/R) | `80` | `4` | `±60` |
| **Hips** | `hip_yaw`, `hip_roll`, `hip_pitch` (L/R) | `300` | `12` | `±180` |
| **Knees** | `knee` (L/R) | `300` | `12` | `±220` |
| **Ankles** | `ankle_pitch`, `ankle_roll` (L/R) | `120` | `6` | `±90` |

---

## Observation & Action Spaces (`env.py`)

* **Action Space (`Box(-1, 1, (22,))`)**: Target joint position offsets scaled by `ACTION_SCALE` around the `home` pose.
* **Observation Space (`Box(-inf, inf, (87,))`)**:
  1. `pelvis_z` (`1`): Vertical height of the pelvis root body.
  2. `gravity_vec` (`3`): Pelvis-frame "up" vector (`R[2]`) acting as a simulated IMU tilt sensor.
  3. `local_lin_vel` (`3`): Linear velocity `(vx, vy, vz)` rotated into the pelvis local frame (`R.T @ qvel[:3]`).
  4. `local_ang_vel` (`3`): Roll, pitch, and yaw angular velocities (`qvel[3:6]`).
  5. `joint_pos_err` (`22`): Joint angles relative to the `home` pose (`qpos[qadr] - home`).
  6. `joint_vel` (`22`): Scaled joint velocities (`0.1 * qvel[vadr]`).
  7. `last_action` (`22`): Previous filtered action vector (`self.last`) for temporal smoothness.
  8. `command` (`3`): Target velocity command `[vx, vy, yaw_rate]`.
  9. `gait_clock` (`2`): Sinusoidal phase signals `[moving * sin(phase), moving * cos(phase)]` (zeroed when standing).
  10. `foot_contact` (`2`): Binary floor contact flags for `[left_sole, right_sole]`.
  11. `foot_z` (`2`): Clipped sole clearance height above the floor (`[-0.05, 0.5] m`).
  12. `foot_ahead` (`2`): Longitudinal position of each sole relative to the pelvis along the robot's heading vector.

---

## Reward Function Weights (`env.py`)

At every 20 ms control step, `HumanoidEnv` sums the active reward terms in `self.terms`:

### Core Stability & Tracking Terms (Active in `stand` and `walk`)

| Term Key | Weight / Formula | Purpose & Behavior |
| :--- | :--- | :--- |
| **`alive`** | `+1.0` (`stand`) / `+0.5` (`walk`) | Constant survival bonus per step to prevent early termination. |
| **`upright`** | `+1.0 * R[2, 2]` | Rewards keeping the pelvis vertical Z-axis aligned with world up (`1.0` when perfectly upright). |
| **`height`** | `+1.0 * exp(-40 * (z - h0)²)` | Gaussian reward keeping pelvis height `z` close to nominal standing height `h0`. |
| **`velocity`** | `W * exp(-6.0 * ((ahead - cx)² + (left - cy)²))` | Tracks commanded forward (`cx`) and lateral (`cy`) velocity (`W = 2.0` for `stand`, `4.0` for `walk`). |
| **`progress`** | `+3.0 * clip(ahead * sign(cx), -0.5, abs(cx))` | Linear velocity progress incentive encouraging forward movement along commanded direction (`0.0` when `cx = 0`). |
| **`turning`** | `+2.5 * exp(-12 * yaw_rate_err²) - 1.5 * yaw_rate_err²` | Tracks commanded yaw angular velocity (`turn`). When `abs(turn) < 0.05` during `walk`, subtracts `-2.5 * heading_err²` to prevent heading drift. |
| **`torque`** | `-0.25 * mean((force / forcerange)²)` | Penalizes high actuator effort to promote energy-efficient posture and gait. |
| **`smooth`** | `-0.015 * sum((action - last)²)` | First-order action rate penalty preventing sudden control spikes. |
| **`jerk`** | `-0.015 * sum((action - 2*last + prev_last)²)` | Second-order action acceleration penalty eliminating high-frequency joint jitter. |
| **`joint_vel`** | `-0.01 * mean(qvel[vadr]²)` | Dampens excessive joint speeds. |
| **`posture`** | `-0.25*torso - 0.12*arm_side - 0.015*arm_swing - W_leg*leg - W_yaw*yaw` | Keeps joints near `home` pose. `W_leg` is `0.12` (`stand`) or `0.02` (`walk`); `W_yaw` is `0.05` while turning or `0.60` when walking straight. |
| **`orientation`** | `-0.35*(R[2,0]² + R[2,1]²) - 1.5*max(0, -R[2,0])² - 0.05*(wx² + wy²)` | Penalizes torso tilt, pitch/roll angular velocity, and adds an extra `-1.5` penalty against backward lean (`-R[2, 0]`). |
| **`foot_slip`** | `-0.5 * sum(v_xy²)` *(for touching feet)* | Penalizes horizontal sole sliding velocity while a foot is in contact with the ground. |
| **`ground_force`** | `-0.5 * sum(max(0, (|Fz| - 350) / 350)²)` | Penalizes ground reaction forces exceeding `350 N` to discourage foot stomping. |

### Locomotion-Specific Terms (Active when `task == "walk"` and `moving == True`)

| Term Key | Weight / Formula | Purpose & Behavior |
| :--- | :--- | :--- |
| **`arm_swing`** | `+0.8 * exp(-8.0 * arm_err)` | Rewards natural counter-swinging of `left_shoulder_pitch` and `right_shoulder_pitch` out of phase with the legs (`amp = 0.35 * clip(|cx|, 0.25, 1.0)`). |
| **`double_support`** | `-1.2` *(if both feet touch floor)* | Discourages keeping both feet planted simultaneously while moving, forcing dynamic single-support steps. |
| **`foot_clearance`** | `+sin(local_phase) * (18.0 * swing_z + 1.5 * knee_flex)` | Rewards lifting the scheduled swing foot (up to `0.15 m`) and flexing the knee (`> 0.40 rad`) at mid-swing. |
| **`symmetry`** | `-6.0 * abs(air_ema[0] - air_ema[1])` | Penalizes limping by enforcing equal exponential moving averages (`air_ema`) of left and right swing times. |
| **`step`** | `+3.5 * min(swing_air_time, 0.45)` | Rewards sustained single-leg swing duration up to `0.45 s` (zeroed if a foot hangs > `0.65 s`). |
| **`gait_clock`** | `+2.0` *(if `desired_swing == actual_swing`)* | Rewards matching actual foot contact states (`left`/`right` air vs. stance) to the internal sinusoidal `phase` clock. |
| **`swap`** | `+12.0` *(on valid forward foot landing)* | Sparse milestone bonus awarded when the swing foot lands at least `0.04 m` ahead of the stance foot after clearing `0.04 m` height. |
| **`impact`** | `-3.5 * downward_speed²` *(at touchdown)* | Penalizes downward vertical foot velocity at the exact instant of ground contact for soft landings. |

---

## Termination, Curriculum & Domain Randomization (`env.py`)

* **Fall Termination (`fell`)**: Episode terminates early if pelvis height drops below `0.6 * self.h0` or torso uprightness `R[2, 2] < 0.6`.
* **Timeout (`timeout`)**: Episode ends cleanly after `1000` control steps (`20.0 seconds` of simulated time).
* **Push Curriculum (`self.level`)**: Every `150` steps (`3.0 s`), a random horizontal velocity impulse `level * uniform(-1, 1, 2)` is applied to the pelvis. `level` starts at `0.2`, increases by `+0.1` (up to `1.0`) upon surviving a full 1000-step episode, and decreases by `-0.05` (down to `0.1`) on a fall.
* **Domain Randomization (`randomize=True`)**:
  * Ground friction: `× uniform(0.6, 1.3)`
  * Body mass & inertia: `× uniform(0.85, 1.15)` per body
  * Motor strength (`kp`): `× uniform(0.85, 1.15)` per actuator
  * Joint damping (`dof_damping`): `× uniform(0.85, 1.15)` per joint
  * Motor latency (`self.delay`): `50%` chance per episode of a `20 ms` (1-step) action delay
  * Observation noise: Additive Gaussian noise `N(0, 0.01)` on all 87 inputs
  * Command resampling: New target `[vx, vy, yaw_rate]` every `250` steps (`5.0 s`) during `walk` (`15%` stop, `40%` straight, `45%` omnidirectional)

---

## PPO Training Hyperparameters (`train.py`)

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `n_envs` | `os.cpu_count()` | Number of parallel `SubprocVecEnv` worker environments collecting rollouts simultaneously. |
| `n_steps` | `1024` | Rollout buffer steps collected per environment before each policy update. |
| `batch_size` | `512` | Minibatch size used during stochastic gradient descent updates. |
| `n_epochs` | `5` | Number of passes over the rollout buffer per PPO update. |
| `learning_rate` | `3e-4` | Adam optimizer step size. |
| `gamma` | `0.99` | Discount factor balancing immediate stability with long-horizon survival. |
| `net_arch` | `[256, 256]` | Two-layer MLP architecture (256 hidden units each) for both actor and critic networks. |
| `log_std_init` | `-1.0` | Initial log standard deviation (`std ≈ 0.368`) for Gaussian action exploration. |
| `VecNormalize` | Enabled | Running mean/variance normalization saved alongside checkpoints (`runs/<task>_norm.pkl`). |
