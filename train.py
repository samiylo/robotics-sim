"""python train.py --task walk                  continues where it left off
   python train.py --task walk --fresh          starts over
   python train.py --task walk --resume stand   starts from another saved policy"""
import argparse, os, time
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from env import HumanoidEnv

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["stand", "walk"], default="stand")
    p.add_argument("--steps", type=int, default=5_000_000)
    p.add_argument("--resume", help="start from another task's saved policy")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--fresh", action="store_true", help="ignore the saved policy")
    a = p.parse_args()
    if not (a.watch or a.fresh or a.resume) and os.path.exists(f"runs/{a.task}.zip"):
        a.resume = a.task
    print(f"Resuming from runs/{a.resume}" if a.resume else "Starting a new policy")

    if a.watch:
        venv = DummyVecEnv([lambda: HumanoidEnv(a.task, render_mode="human")])
        venv = VecNormalize.load(f"runs/{a.task}_norm.pkl", venv)
        venv.training = False
        model = PPO.load(f"runs/{a.task}", device="cpu")
        obs = venv.reset()
        while True:
            obs = venv.step(model.predict(obs, deterministic=True)[0])[0]

    venv = make_vec_env(HumanoidEnv, n_envs=os.cpu_count(), vec_env_cls=SubprocVecEnv,
                        env_kwargs={"task": a.task, "randomize": True})
    if a.resume:
        venv = VecNormalize.load(f"runs/{a.resume}_norm.pkl", venv)
        model = PPO.load(f"runs/{a.resume}", env=venv, device="cpu")
    else:
        venv = VecNormalize(venv)
        model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=512, n_epochs=5,
                    learning_rate=3e-4, gamma=0.99, verbose=1, device="cpu",
                    policy_kwargs={"net_arch": [256, 256], "log_std_init": -1.0})
    os.makedirs("runs", exist_ok=True)

    history = f"runs/history/{a.task}_{time.strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(history, exist_ok=True)

    log = f"runs/{a.task}_progress.csv"
    if not a.resume and os.path.exists(log):
        os.remove(log)

    class Checkpoint(BaseCallback):  # latest copy every rollout, a numbered one every 500k steps
        saved = None
        def _on_step(self):
            return True
        def _on_rollout_end(self):
            venv.save(f"runs/{a.task}_norm.pkl")
            eps = self.model.ep_info_buffer
            if eps:
                levels = self.training_env.get_attr("level")
                with open(log, "a") as f:
                    f.write(f"{self.num_timesteps},{sum(e['l'] for e in eps) / len(eps):.1f},"
                            f"{sum(e['r'] for e in eps) / len(eps):.1f},"
                            f"{sum(levels) / len(levels):.2f}\n")
            self.model.save(f"runs/{a.task}")
            if self.saved is None or self.num_timesteps - self.saved >= 500_000:
                self.saved = self.num_timesteps
                self.model.save(f"{history}/{self.num_timesteps}")
                venv.save(f"{history}/{self.num_timesteps}_norm.pkl")

    try:
        model.learn(a.steps, callback=Checkpoint(), reset_num_timesteps=not a.resume)
    except KeyboardInterrupt:
        print("Stopped early, saving.")
    model.save(f"runs/{a.task}")
    venv.save(f"runs/{a.task}_norm.pkl")
