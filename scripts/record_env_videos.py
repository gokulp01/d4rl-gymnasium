import argparse
import os
from pathlib import Path

import numpy as np
import imageio.v2 as imageio


def _ensure_mujoco_env():
    default_mujoco = Path.home() / ".mujoco" / "mujoco210"
    if "MUJOCO_PY_MUJOCO_PATH" not in os.environ and default_mujoco.exists():
        os.environ["MUJOCO_PY_MUJOCO_PATH"] = str(default_mujoco)
    if default_mujoco.exists():
        bin_path = str(default_mujoco / "bin")
        ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        if bin_path not in ld_path.split(":"):
            os.environ["LD_LIBRARY_PATH"] = f"{bin_path}:{ld_path}" if ld_path else bin_path
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")


_ensure_mujoco_env()

import d4rl
from d4rl.utils.api_compat import reset_env, step_env
from d4rl.utils.env_list import ALL_ENVS, ENVS
from d4rl.utils.registration import make as make_env


def _normalize_frame(frame):
    if isinstance(frame, (tuple, list)) and frame:
        frame = frame[0]
    if isinstance(frame, np.ndarray) and frame.ndim == 3:
        return frame
    return None


def render_frame(env):
    frame = None
    try:
        frame = _normalize_frame(env.render(mode="rgb_array"))
    except Exception:
        frame = None
    if frame is None:
        try:
            frame = _normalize_frame(env.render())
        except Exception:
            frame = None
    if frame is None:
        try:
            unwrapped = env.unwrapped if hasattr(env, "unwrapped") else env
            if hasattr(unwrapped, "mujoco_renderer"):
                frame = _normalize_frame(unwrapped.mujoco_renderer.render("rgb_array"))
        except Exception:
            pass
    if frame is None:
        try:
            from d4rl.kitchen.adept_envs.franka.kitchen_multitask_v0 import KitchenTaskRelaxV1

            if isinstance(env, KitchenTaskRelaxV1):
                frame = _normalize_frame(KitchenTaskRelaxV1.render(env, mode="rgb_array"))
        except Exception:
            pass
    if frame is None:
        try:
            unwrapped = env.unwrapped if hasattr(env, "unwrapped") else env
            if hasattr(unwrapped, "sim") and hasattr(unwrapped.sim, "render"):
                sim_frame = unwrapped.sim.render(width=480, height=480, camera_name=None)
                if isinstance(sim_frame, np.ndarray) and sim_frame.ndim == 3:
                    frame = sim_frame[::-1, :, :]
        except Exception:
            pass
    if frame is None:
        try:
            frame = _normalize_frame(env.render(mode="rgb_array"))
        except Exception:
            return None
    return frame


def record_env(env_name, output_dir, episodes, max_steps, seed, fps):
    try:
        env = make_env(env_name, render_mode="rgb_array")
    except TypeError:
        env = make_env(env_name)
    except Exception as exc:
        return False, f"init failed: {exc}"

    # Drop gymnasium wrappers that expect 5-tuple steps from old-style envs.
    if hasattr(env, "unwrapped"):
        env = env.unwrapped

    # Some D4RL envs ignore render_mode during construction; set it post-hoc.
    try:
        if hasattr(env, "render_mode") and env.render_mode is None:
            env.render_mode = "rgb_array"
        if hasattr(env, "unwrapped") and hasattr(env.unwrapped, "render_mode") and env.unwrapped.render_mode is None:
            env.unwrapped.render_mode = "rgb_array"
    except Exception:
        pass

    frames = []
    for episode in range(episodes):
        episode_seed = None if seed is None else seed + episode
        reset_env(env, seed=episode_seed)
        frame = render_frame(env)
        if frame is not None:
            frames.append(frame)
        for _ in range(max_steps):
            action = env.action_space.sample()
            _, _, done, _ = step_env(env, action)
            frame = render_frame(env)
            if frame is not None:
                frames.append(frame)
            if done:
                break

    env.close()

    if not frames:
        return False, "no frames rendered"

    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / f"{env_name}.mp4"
    with imageio.get_writer(video_path, fps=fps) as writer:
        for frame in frames:
            writer.append_data(frame)
    return True, None


def parse_args():
    parser = argparse.ArgumentParser(description="Record D4RL env rollouts to mp4.")
    parser.add_argument("--output-dir", type=Path, default=Path("videos"), help="Directory to save mp4 files.")
    parser.add_argument("--episodes", type=int, default=1, help="Episodes to record per env.")
    parser.add_argument("--max-steps", type=int, default=1000, help="Max steps per episode.")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second for the mp4.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for resets.")
    parser.add_argument("--env", action="append", dest="envs", default=[], help="Env id(s) to record. Repeatable.")
    parser.add_argument("--include-bullet", action="store_true", help="Include Bullet envs in the default list.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on the first failure.")
    parser.add_argument("--list", action="store_true", help="List available env ids and exit.")
    return parser.parse_args()


def main():
    args = parse_args()
    envs_default = ALL_ENVS if args.include_bullet else ENVS
    if args.list:
        for env_name in envs_default:
            print(env_name)
        return

    envs = args.envs or envs_default
    failures = []
    for env_name in envs:
        print(f"Recording {env_name}...")
        ok, reason = record_env(
            env_name=env_name,
            output_dir=args.output_dir,
            episodes=args.episodes,
            max_steps=args.max_steps,
            seed=args.seed,
            fps=args.fps,
        )
        if not ok:
            msg = f"{env_name}: {reason}"
            failures.append(msg)
            print(f"  failed: {reason}")
            if args.fail_fast:
                break
        else:
            print(f"  saved to {args.output_dir / f'{env_name}.mp4'}")

    if failures:
        print("\nFailures:")
        for msg in failures:
            print(f"  {msg}")


if __name__ == "__main__":
    main()
