"""python ui.py   then open http://localhost:8000"""
import json, os, pickle, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import mujoco
from env import HumanoidEnv, GAIT_FREQ, ACTION_SCALE

HERE = os.path.dirname(os.path.abspath(__file__))
env = HumanoidEnv()
env.reset()
m, d = env.m, env.d
names = [m.actuator(i).name for i in range(m.nu)]
lock = threading.Lock()
s = dict(
    mode="hold",
    task="stand",
    pinned=False,
    paused=False,
    fallen=False,
    note="",
    slow=False,
    cmd=[0.0, 0.0, 0.0],
    waypoint=None,
    teleop=False,
)
manual = env.home.copy()
policy = None          # (model, normalizer, file time)

def load_policy():
    """Load the latest checkpoint, and reload whenever training saves a new one."""
    global policy
    path = os.path.join(HERE, "runs", s["task"])
    try:
        stamp = os.path.getmtime(path + ".zip")
        if policy and policy[2] == (path, stamp):
            return
        from stable_baselines3 import PPO
        with open(path + "_norm.pkl", "rb") as f:
            norm = pickle.load(f)
        model = PPO.load(path, device="cpu")
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError("observation space changed — retrain with --fresh")
        policy = (model, norm, (path, stamp))
        s["note"] = "Policy saved " + time.strftime("%H:%M:%S", time.localtime(stamp))
    except Exception as e:
        policy, s["note"] = None, f"No usable '{s['task']}' policy yet ({e})"

def reset():
    env.reset()
    s["fallen"] = False
    s["waypoint"] = None

def _update_waypoint_command():
    """Proportional steering controller guiding the robot toward s['waypoint']."""
    wp = s["waypoint"]
    if wp is None:
        return
    pos = d.qpos[:2]
    dx, dy = float(wp[0] - pos[0]), float(wp[1] - pos[1])
    dist = float(np.hypot(dx, dy))
    if dist < 0.22:
        s["waypoint"] = None
        s["cmd"] = [0.0, 0.0, 0.0]
        return

    R = env._rot()
    heading = float(np.arctan2(R[1, 0], R[0, 0]))
    desired_heading = float(np.arctan2(dy, dx))
    heading_err = float(np.arctan2(np.sin(desired_heading - heading), np.cos(desired_heading - heading)))

    turn = float(np.clip(1.6 * heading_err, -0.8, 0.8))
    align = max(0.0, float(np.cos(heading_err)))
    speed = float(np.clip(0.85 * dist, 0.25, 0.85)) * (align ** 2)
    s["cmd"] = [round(speed, 2), 0.0, round(turn, 2)]

def tick():
    """One 20 ms control step."""
    if s["waypoint"] is not None and not s["teleop"]:
        _update_waypoint_command()

    action = np.zeros(m.nu)
    env.command = np.array(s["cmd"], dtype=np.float32)
    env.task = s["task"]
    if s["mode"] == "policy" and policy:
        action = policy[0].predict(policy[1].normalize_obs(env._obs()), deterministic=True)[0]
    alpha = 0.85 if s["task"] == "stand" else 0.70
    filtered_action = alpha * action + (1.0 - alpha) * env.last
    target = env.home + ACTION_SCALE * filtered_action
    if s["mode"] == "manual":
        target = manual
    elif s["mode"] == "wave":
        w = np.sin(3 * d.time)
        target = env.home.copy()
        target[names.index("right_shoulder_roll")] = -2.3
        target[names.index("right_elbow")] = -1.0 + 0.6 * w
        target[names.index("waist_yaw")] = 0.2 * np.sin(d.time)
    d.ctrl[:] = target
    for _ in range(4):
        mujoco.mj_step(m, d)
        if s["pinned"]:  # hang the pelvis in the air
            d.qpos[:7] = [0, 0, env.h0 + 0.25, 1, 0, 0, 0]
            d.qvel[:6] = 0
    mujoco.mj_forward(m, d)
    if s["task"] == "walk" and np.linalg.norm(env.command) > 0.05:
        env.phase = (env.phase + 2 * np.pi * GAIT_FREQ * 0.02) % (2 * np.pi)
    touching = np.array([any(f in (c.geom1, c.geom2) for c in d.contact) for f in env.feet], dtype=bool)
    if s["task"] == "walk":
        env.air = np.where(touching, 0.0, env.air + 0.02)
        env.air_ema = 0.985 * env.air_ema + 0.015 * (~touching).astype(float)
    env.terms = env.reward_terms(action, touching.astype(np.float32))
    env.prev_last = env.last.copy()
    env.last = filtered_action.copy()
    s["fallen"] = not s["pinned"] and bool(d.qpos[2] < 0.6 * env.h0 or env._rot()[2, 2] < 0.6)

def loop():
    fallen_for, n = 0, 0
    while True:
        start = time.time()
        with lock:
            if s["mode"] == "policy" and n % 100 == 0:
                load_policy()
            if not s["paused"]:
                tick()
                fallen_for = fallen_for + 1 if s["fallen"] else 0
                if fallen_for > 75:
                    reset()
        n += 1
        time.sleep(max(0, (0.08 if s["slow"] else 0.02) - (time.time() - start)))

def progress():
    try:
        with open(os.path.join(HERE, "runs", s["task"] + "_progress.csv")) as f:
            rows = [[float(x) for x in line.split(",")]
                    for line in f if line.endswith("\n") and line.count(",") in (2, 3)]
        return rows[::max(1, len(rows) // 300)]
    except (OSError, ValueError):
        return []

def state():
    geoms = [[int(m.geom_type[i]), d.geom_xpos[i].round(3).tolist(),
              d.geom_xmat[i].round(3).tolist(), m.geom_size[i].tolist()]
             for i in range(m.ngeom) if m.geom_type[i] != mujoco.mjtGeom.mjGEOM_PLANE]
    R = env._rot()
    heading = float(np.arctan2(R[1, 0], R[0, 0]))
    speed = float(d.qvel[0] * np.cos(heading) + d.qvel[1] * np.sin(heading))
    feet = [any(m.geom(n + "_sole").id in (c.geom1, c.geom2) for c in d.contact) for n in ("left", "right")]
    return dict(s, heading=heading, speed=speed, feet=feet, terms=env.terms, geoms=geoms, center=d.qpos[:2].tolist(), height=float(d.qpos[2]))

def command(c):
    k, v = c["key"], c.get("value")
    if k == "reset":
        reset()
    elif k == "push":
        d.qvel[:2] += np.random.uniform(-0.8, 0.8, 2)
    elif k == "joint":
        manual[int(c["index"])] = float(v)
    elif k == "cmd":
        s["cmd"] = [float(x) for x in v]
        if c.get("teleop") is not None:
            s["teleop"] = bool(c["teleop"])
        if s["teleop"] or c.get("clear_waypoint"):
            s["waypoint"] = None
    elif k == "waypoint":
        if v is None:
            s["waypoint"] = None
            s["cmd"] = [0.0, 0.0, 0.0]
        else:
            s["waypoint"] = [float(v[0]), float(v[1])]
            s["teleop"] = False
            if s["mode"] != "policy":
                s["mode"] = "policy"
            s["task"] = "walk"
            load_policy()
    elif k in ("mode", "task", "pinned", "paused", "slow"):
        s[k] = v
        s["note"] = ""
        if s["mode"] == "policy":
            load_policy()

class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json"):
        data = body.encode("utf-8")
        try:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass

    def do_GET(self):
        if self.path == "/state":
            with lock:
                body = json.dumps(state())
            return self.send(body)
        if self.path == "/progress":
            return self.send(json.dumps(progress()))
        if self.path == "/joints":
            rng = m.jnt_range[m.actuator_trnid[:, 0]]
            return self.send(json.dumps([[n, *r, h] for n, r, h in zip(names, rng.tolist(), env.home.tolist())]))
        with open(os.path.join(HERE, "ui.html"), encoding="utf-8") as f:
            self.send(f.read(), "text/html; charset=utf-8")

    def do_POST(self):
        # JSON only, so other websites open in your browser cannot send commands
        if self.headers.get("Content-Type") != "application/json":
            return self.send_error(415)
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            return self.send("{}")
        try:
            c = json.loads(self.rfile.read(length))
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError, json.JSONDecodeError):
            return
        with lock:
            command(c)
        self.send("{}")

    def log_message(self, *args):
        pass

if __name__ == "__main__":
    threading.Thread(target=loop, daemon=True).start()
    print("Open http://localhost:8000")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
