import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot.xml")
# Balanced spawn pose so the center of mass starts directly over the soles
BENT = {"hip_pitch": -0.2, "knee": 0.4, "ankle_pitch": -0.2, "elbow": -0.3}
KP_SCALE = 1.00        # Full stiffness for crisp hip/knee support
KD_SCALE = 1.15        # Light damping to absorb high-frequency jitter without lag
ANKLE_KP_SCALE = 0.90  # Firm enough for static balance, compliant enough for landing
ANKLE_KD_SCALE = 1.20  # Controlled ankle damping
GAIT_FREQ = 1.15       # Walking cadence (Hz)
ACTION_SCALE = 0.85    # Joint range (±0.85 rad) for clean knee lift

def compute_gait_freq(command):
    return GAIT_FREQ

class HumanoidEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(self, task="stand", render_mode=None, randomize=False):
        self.randomize, self.level, self.terms = randomize, 0.2, {}
        self.task, self.render_mode, self.viewer = task, render_mode, None
        self.m = mujoco.MjModel.from_xml_path(XML)
        self.d = mujoco.MjData(self.m)
        names = [self.m.actuator(i).name for i in range(self.m.nu)]
        self.qadr = np.array([self.m.joint(n).qposadr[0] for n in names])
        self.vadr = np.array([self.m.joint(n).dofadr[0] for n in names])
        self.home = np.array([next((v for k, v in BENT.items() if k in n), 0.0) for n in names])

        # Group joints for targeted posture freedom & symmetric arm/leg control
        self.arm_swing_mask = np.array([any(k in n for k in ("shoulder_pitch", "elbow")) for n in names])
        self.arm_side_mask = np.array([any(k in n for k in ("shoulder_roll", "shoulder_yaw", "wrist")) for n in names])
        self.leg_swing_mask = np.array([any(k in n for k in ("hip_pitch", "hip_roll", "knee", "ankle_pitch")) for n in names])
        self.yaw_mask = np.array(["hip_yaw" in n or "waist_yaw" in n for n in names])
        self.ankle_mask = np.array(["ankle" in n for n in names])
        self.torso_mask = ~(self.arm_swing_mask | self.arm_side_mask | self.leg_swing_mask | self.yaw_mask)

        self.knee_idx = [i for i, n in enumerate(names) if "knee" in n]
        self.left_shoulder_idx = next((i for i, n in enumerate(names) if "left_shoulder_pitch" in n), None)
        self.right_shoulder_idx = next((i for i, n in enumerate(names) if "right_shoulder_pitch" in n), None)

        # Tune PD controller gains (scale dof_damping only so damping isn't double-counted)
        kp_mult = np.where(self.ankle_mask, ANKLE_KP_SCALE, KP_SCALE)
        kd_mult = np.where(self.ankle_mask, ANKLE_KD_SCALE, KD_SCALE)
        self.m.actuator_gainprm[:, 0] *= kp_mult
        self.m.actuator_biasprm[:, 1] *= kp_mult
        self.m.dof_damping[self.vadr] *= kd_mult
        mujoco.mj_setConst(self.m, self.d)

        # Set the start height so the soles just touch the floor
        self.q0 = self.m.qpos0.copy()
        self.q0[self.qadr] = self.home
        self.d.qpos[:] = self.q0
        mujoco.mj_forward(self.m, self.d)
        sole = self.m.geom("left_sole").id
        self.sole_z0 = float(self.d.geom_xpos[sole][2])
        self.q0[2] -= self.sole_z0 - self.m.geom_size[sole][2]
        self.h0 = self.q0[2]
        self.sole_radius = float(self.m.geom_size[sole][2])

        self.nominal = {k: getattr(self.m, k).copy() for k in
                        ("geom_friction", "body_mass", "body_inertia",
                         "actuator_gainprm", "actuator_biasprm", "dof_damping")}
        self.feet = [self.m.geom(s + "_sole").id for s in ("left", "right")]
        self.foot_bodies = [self.m.geom_bodyid[f] for f in self.feet]
        self.command = np.zeros(3)
        self.target_command = np.zeros(3)
        self.target_yaw = 0.0
        self.last = np.zeros(self.m.nu)
        self.prev_last = np.zeros(self.m.nu)
        self.phase = 0.0
        self.swing_peak_z = np.zeros(2)
        self.air_ema = np.full(2, 0.15)
        n = self.m.nu
        self.action_space = spaces.Box(-1, 1, (n,), np.float32)
        # 13 base + 3*n joints + 2 gait clock + 6 foot states = 87 dimensions
        self.observation_space = spaces.Box(-np.inf, np.inf, (21 + 3 * n,), np.float32)

    def _rot(self):
        return self.d.xmat[self.m.body("pelvis").id].reshape(3, 3)

    def _foot_states(self):
        R = self._rot()
        pelvis_xy = self.d.body("pelvis").xpos[:2]
        heading_vec = R[:2, 0]
        touching = np.array([any(f in (c.geom1, c.geom2) for c in self.d.contact)
                             for f in self.feet], dtype=np.float32)
        foot_z = np.clip(self.d.geom_xpos[self.feet][:, 2] - self.sole_radius, -0.05, 0.5).astype(np.float32)
        foot_ahead = ((self.d.geom_xpos[self.feet][:, :2] - pelvis_xy) @ heading_vec).astype(np.float32)
        return touching, foot_z, foot_ahead

    def _obs(self):
        R = self._rot()
        moving = float(np.linalg.norm(self.command) > 0.05)
        clock = np.array([moving * np.sin(self.phase), moving * np.cos(self.phase)], dtype=np.float32)
        touching, foot_z, foot_ahead = self._foot_states()
        return np.concatenate([
            [self.d.qpos[2]],
            R[2],                              # "up" in the pelvis frame (IMU)
            R.T @ self.d.qvel[:3],             # linear velocity, pelvis frame
            self.d.qvel[3:6],                  # angular velocity (already local)
            self.d.qpos[self.qadr] - self.home,
            0.1 * self.d.qvel[self.vadr],
            self.last,
            self.command,
            clock,
            touching,
            foot_z,
            foot_ahead,
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.m, self.d)
        if self.randomize:                  # a slightly different robot each episode
            u = self.np_random.uniform
            for k, v in self.nominal.items():
                getattr(self.m, k)[:] = v
            self.m.geom_friction[:, 0] *= u(0.6, 1.3)
            scale = u(0.85, 1.15, self.m.nbody)
            self.m.body_mass[:] *= scale
            self.m.body_inertia[:] *= scale[:, None]
            motor = u(0.85, 1.15, self.m.nu)
            self.m.actuator_gainprm[:, 0] *= motor
            self.m.actuator_biasprm[:, 1] *= motor
            damp = u(0.85, 1.15, self.m.nu)
            self.m.dof_damping[self.vadr] *= damp
            mujoco.mj_setConst(self.m, self.d)
            mujoco.mj_resetData(self.m, self.d)
        self.delay = self.randomize and self.np_random.random() < 0.5
        self.air = np.zeros(2)
        self.swing_peak_z = np.zeros(2)
        self.air_ema = np.full(2, 0.15)
        self.was_down, self.last_foot = np.ones(2, bool), -1
        self.target_command = self._new_command()
        self.command = self.target_command.copy()
        self.d.qpos[:] = self.q0
        self.d.qpos[self.qadr] += self.np_random.uniform(-0.03, 0.03, self.m.nu)
        self.d.ctrl[:] = self.home
        self.last, self.prev_last, self.t = np.zeros(self.m.nu), np.zeros(self.m.nu), 0
        self.target_yaw = 0.0
        self.phase = 0.0 if self.np_random.random() < 0.5 else float(np.pi)
        mujoco.mj_forward(self.m, self.d)
        return self._obs(), {}

    def _new_command(self):
        if self.task != "walk":
            return np.zeros(3)
        if not self.randomize:
            return np.array([0.6, 0.0, 0.0])
        r = self.np_random.random()
        if r < 0.15:                                    # 15% practice stopping
            return np.zeros(3)
        if r < 0.55:                                    # 40% straight-line walking
            return np.array([self.np_random.uniform(0.3, 1.0), 0.0, 0.0])
        return self.np_random.uniform([-0.4, -0.3, -0.8], [1.0, 0.3, 0.8])

    def _foot_slip_penalty(self, touching):
        slip = 0.0
        for i, body_id in enumerate(self.foot_bodies):
            if touching[i]:
                vel = np.zeros(6)
                mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, body_id, vel, 0)
                slip += float(np.sum(np.square(vel[3:5])))
        return -0.5 * slip

    def _ground_impact_penalty(self):
        thresh = 350.0
        normal_force_sq = 0.0
        for c in self.d.contact:
            if c.geom1 in self.feet or c.geom2 in self.feet:
                f = np.zeros(6)
                mujoco.mj_contactForce(self.m, self.d, c.efc_address, f)
                excess = max(0.0, abs(float(f[0])) - thresh) / thresh
                normal_force_sq += excess ** 2
        return -0.5 * normal_force_sq

    def reward_terms(self, action, touching=None):
        R = self._rot()
        vx, vy = self.d.qvel[0], self.d.qvel[1]
        yaw = np.arctan2(R[1, 0], R[0, 0])
        ahead = np.cos(yaw) * vx + np.sin(yaw) * vy
        left = -np.sin(yaw) * vx + np.cos(yaw) * vy
        cx, cy, turn = self.command
        moving = self.task == "walk" and np.linalg.norm(self.command) > 0.05

        torque = np.mean(np.square(self.d.actuator_force / self.m.actuator_forcerange[:, 1]))
        q_err = np.square(self.d.qpos[self.qadr] - self.home)
        torso_posture = np.mean(q_err[self.torso_mask]) if np.any(self.torso_mask) else 0.0
        arm_swing_posture = np.mean(q_err[self.arm_swing_mask]) if np.any(self.arm_swing_mask) else 0.0
        arm_side_posture = np.mean(q_err[self.arm_side_mask]) if np.any(self.arm_side_mask) else 0.0
        yaw_posture = np.mean(q_err[self.yaw_mask]) if np.any(self.yaw_mask) else 0.0
        leg_weight = 0.02 if moving else 0.12
        leg_posture = np.mean(q_err[self.leg_swing_mask]) if np.any(self.leg_swing_mask) else 0.0

        backward_lean = max(0.0, -float(R[2, 0]))
        orientation_pen = -0.35 * (R[2, 0] ** 2 + R[2, 1] ** 2) - 1.5 * (backward_lean ** 2)
        ang_vel_pen = -0.05 * float(self.d.qvel[3] ** 2 + self.d.qvel[4] ** 2)

        yaw_rate_err = float(self.d.qvel[5] - turn)
        turning_reward = 2.5 * np.exp(-12.0 * (yaw_rate_err ** 2)) - 1.5 * (yaw_rate_err ** 2)
        if abs(turn) < 0.05 and self.task == "walk":
            heading_err = float(np.arctan2(np.sin(yaw - self.target_yaw), np.cos(yaw - self.target_yaw)))
            turning_reward -= 2.5 * (heading_err ** 2)

        yaw_joint_weight = 0.05 if abs(turn) > 0.05 else 0.6

        terms = {
            "alive": 0.5 if self.task == "walk" else 1.0,
            "upright": float(R[2, 2]),
            "height": float(np.exp(-40 * (self.d.qpos[2] - self.h0) ** 2)),
            "velocity": float((4.0 if self.task == "walk" else 2.0) * np.exp(-6.0 * ((ahead - cx) ** 2 + (left - cy) ** 2))),
            "progress": float(3.0 * np.clip(ahead * np.sign(cx), -0.5, abs(cx))),
            "turning": float(turning_reward),
            "torque": float(-0.25 * torque),
            "smooth": float(-0.015 * np.sum(np.square(action - self.last))),
            "jerk": float(-0.015 * np.sum(np.square(action - 2 * self.last + self.prev_last))),
            "joint_vel": float(-0.01 * np.mean(np.square(self.d.qvel[self.vadr]))),
            "posture": float(-0.25 * torso_posture - 0.12 * arm_side_posture - 0.015 * arm_swing_posture - leg_weight * leg_posture - yaw_joint_weight * yaw_posture),
            "orientation": float(orientation_pen + ang_vel_pen),
        }

        if self.left_shoulder_idx is not None and self.right_shoulder_idx is not None and moving:
            amp = 0.35 * np.clip(abs(cx), 0.25, 1.0)
            target_l = self.home[self.left_shoulder_idx] - amp * np.sin(self.phase)
            target_r = self.home[self.right_shoulder_idx] + amp * np.sin(self.phase)
            q_l = float(self.d.qpos[self.qadr[self.left_shoulder_idx]])
            q_r = float(self.d.qpos[self.qadr[self.right_shoulder_idx]])
            arm_err = (q_l - target_l) ** 2 + (q_r - target_r) ** 2
            terms["arm_swing"] = float(0.8 * np.exp(-8.0 * arm_err))
        else:
            terms["arm_swing"] = 0.0

        if touching is not None:
            touch_bool = touching > 0.5
            n_down = int(touch_bool.sum())
            terms["foot_slip"] = self._foot_slip_penalty(touch_bool)
            terms["ground_force"] = self._ground_impact_penalty()

            if moving:
                terms["double_support"] = -1.2 if n_down == 2 else 0.0
                foot_z = self.d.geom_xpos[self.feet][:, 2] - self.sole_radius

                desired_swing = np.array([self.phase < np.pi, self.phase >= np.pi])
                scheduled_idx = 0 if desired_swing[0] else 1
                is_scheduled_swing = desired_swing[scheduled_idx] and not touch_bool[scheduled_idx]

                if is_scheduled_swing:
                    local_phase = self.phase if scheduled_idx == 0 else (self.phase - np.pi)
                    phase_envelope = float(np.sin(local_phase))
                    swing_z = float(np.clip(foot_z[scheduled_idx], 0.0, 0.15))
                    knee_flex = 0.0
                    if len(self.knee_idx) == 2:
                        q_knee = abs(float(self.d.qpos[self.qadr[self.knee_idx[scheduled_idx]]]))
                        knee_flex = float(np.clip(q_knee - 0.40, 0.0, 0.8))
                    terms["foot_clearance"] = float(phase_envelope * (18.0 * swing_z + 1.5 * knee_flex))
                else:
                    terms["foot_clearance"] = 0.0

                terms["symmetry"] = float(-6.0 * abs(self.air_ema[0] - self.air_ema[1]))
            else:
                terms["double_support"] = 0.0
                terms["foot_clearance"] = 0.0
                terms["symmetry"] = 0.0
        return terms

    def step(self, action):
        action = np.clip(action, -1, 1)
        alpha = 0.85 if self.task == "stand" else 0.70
        filtered_action = alpha * action + (1.0 - alpha) * self.last
        applied = self.last if self.delay else filtered_action   # 20 ms motor latency
        self.d.ctrl[:] = self.home + ACTION_SCALE * applied
        if self.t % 150 == 149:                         # shoves grow with skill
            self.d.qvel[:2] += self.level * self.np_random.uniform(-1, 1, 2)
        for _ in range(4):                              # 200 Hz physics, 50 Hz policy
            mujoco.mj_step(self.m, self.d)
        self.t += 1

        self.command = 0.92 * self.command + 0.08 * self.target_command

        R = self._rot()
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        if abs(self.command[2]) >= 0.05:
            self.target_yaw = yaw

        moving = np.linalg.norm(self.command) > 0.05
        if self.task == "walk" and moving:
            self.phase = (self.phase + 2 * np.pi * GAIT_FREQ * 0.02) % (2 * np.pi)

        touching = np.array([any(f in (c.geom1, c.geom2) for c in self.d.contact)
                             for f in self.feet])
        foot_z = self.d.geom_xpos[self.feet][:, 2] - self.sole_radius

        if self.task == "walk":
            self.air = np.where(touching, 0.0, self.air + 0.02)
            self.air_ema = 0.985 * self.air_ema + 0.015 * (~touching).astype(float)
            self.swing_peak_z = np.where(touching, self.swing_peak_z, np.maximum(self.swing_peak_z, foot_z))

        self.terms = self.reward_terms(action, touching.astype(np.float32))

        if self.task == "walk":
            desired_swing = np.array([self.phase < np.pi, self.phase >= np.pi])
            actual_swing = ~touching
            scheduled_idx = 0 if desired_swing[0] else 1

            if moving and touching.sum() == 1 and actual_swing[scheduled_idx]:
                swing = self.air[scheduled_idx]
                self.terms["step"] = float(3.5 * min(swing, 0.45)) if swing < 0.65 else 0.0
            else:
                self.terms["step"] = 0.0

            if moving:
                exact_match = 1.0 if np.array_equal(desired_swing, actual_swing) else 0.0
                self.terms["gait_clock"] = float(2.0 * exact_match)
            else:
                self.terms["gait_clock"] = 0.0

            ahead = self.d.geom_xpos[self.feet][:, :2] @ R[:2, 0]
            self.terms["swap"] = 0.0
            self.terms["impact"] = 0.0
            for i in (0, 1):
                landed = touching[i] and not self.was_down[i]
                if landed:
                    vel = np.zeros(6)
                    mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.foot_bodies[i], vel, 0)
                    downward_speed = max(0.0, -float(vel[5]))
                    self.terms["impact"] -= 3.5 * (downward_speed ** 2)

                    if (i != self.last_foot and ahead[i] > ahead[1 - i] + 0.04
                            and self.swing_peak_z[i] > 0.04 and self.command[0] > 0.1):
                        self.terms["swap"], self.last_foot = 12.0, i
                    self.swing_peak_z[i] = 0.0
            self.was_down = touching

        self.prev_last = self.last.copy()
        self.last = filtered_action.copy()
        if self.randomize and self.t % 250 == 0:        # new target command every 5 s
            self.target_command = self._new_command()

        fell = bool(self.d.qpos[2] < 0.6 * self.h0 or R[2, 2] < 0.6)
        timeout = self.t >= 1000
        if fell:                                        # push curriculum
            self.level = max(0.1, self.level - 0.05)
        elif timeout:
            self.level = min(1.0, self.level + 0.1)
        obs = self._obs()
        if self.randomize:                              # sensor noise
            obs += self.np_random.normal(0, 0.01, obs.shape).astype(np.float32)
        if self.render_mode == "human":
            self.render()
        return obs, sum(self.terms.values()), fell, timeout, {}

    def render(self):
        import time, mujoco.viewer
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.m, self.d)
        self.viewer.sync()
        time.sleep(0.02)

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
