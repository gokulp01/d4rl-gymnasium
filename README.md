# D4RL-Gymnasium


<p align="center">
    <img src="d4rl_update.png" width="500px"/>
</p>

D4RL is an open-source benchmark for offline reinforcement learning. It provides standardized environments and datasets for training and benchmarking algorithms. A supplementary [whitepaper](https://arxiv.org/abs/2004.07219) and [website](https://sites.google.com/view/d4rl/home) are also available.

**This repo is a Gymnasium-compatible fork of upstream D4RL. The original D4RL stays Gym-based and is the canonical reference; this fork keeps the same env IDs/datasets but updates the code to** **Gymnasium**.

Videos generated for the 91 d4rl environments are available in the `videos_mp4` folder--feel free to check it out before proceeding to clone this repo. 

## Requirements

- Linux (Ubuntu/Debian recommended)
- Python 3.10 (uv will manage the venv)
- `uv` installed


## Setup

D4RL-gymnasium can be installed by cloning the repository as follows:
```
git clone https://github.com/gokulp01/d4rl-gymnasium.git
cd d4rl-gymnasium
uv venv .venv
uv pip install -e .
```

## Install MuJoCo 2.1.0 (for mujoco_py)

`mujoco_py` expects the MuJoCo 2.1.0 binaries. The default path used here is:

```
~/.mujoco/mujoco210
```

Download the MuJoCo 2.1.0 release and unpack it to that location, e.g.

```bash
mkdir -p ~/.mujoco
# download from the official MuJoCo 2.1.0 release and unpack to:
# ~/.mujoco/mujoco210
```


## Set environment variables

These are required for `mujoco_py` and headless rendering:

```bash
export MUJOCO_PY_MUJOCO_PATH=~/.mujoco/mujoco210
export LD_LIBRARY_PATH=~/.mujoco/mujoco210/bin:~/.local/glew/lib64:$LD_LIBRARY_PATH
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
```

If you use a different MuJoCo path, update `MUJOCO_PY_MUJOCO_PATH` and `LD_LIBRARY_PATH` accordingly.


## Using D4RL (Gymnasium)

This fork uses the [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) API. Import `d4rl` to register envs, then create them with `gym.make`. A list of supported env IDs is in `d4rl/utils/env_list.py`.

Each task is associated with a fixed offline dataset, which can be obtained with `env.get_dataset()`. This method returns a dictionary with:
- `observations`: An N by observation dimensional array of observations.
- `actions`: An N by action dimensional array of actions.
- `rewards`: An N dimensional array of rewards.
- `terminals`: An N dimensional array of episode termination flags. This is true when episodes end due to termination conditions such as falling over.
- `timeouts`: An N dimensional array of termination flags. This is true when episodes end due to reaching the maximum episode length.
- `infos`: Contains optional task-specific debugging information.



## Use a specific env

```python
import gymnasium as gym
import d4rl  # registers the environments

env = gym.make("halfcheetah-random-v1")
obs, info = env.reset()
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)
done = terminated or truncated
```

Load a dataset (offline data) from the env:

```python
dataset = env.get_dataset()
print(dataset.keys())
```

You can swap the env ID with any of the D4RL IDs, for example:

```
hopper-medium-v1
antmaze-umaze-v0
pen-expert-v1
bullet-halfcheetah-medium-v0
```

## Record videos

All envs (including Bullet):

```bash
uv run python scripts/record_env_videos.py --include-bullet --output-dir videos_mp4
```

Specific env:

```bash
uv run python scripts/record_env_videos.py --env halfcheetah-random-v1 --output-dir videos_mp4
```

Multiple envs:

```bash
uv run python scripts/record_env_videos.py \
  --env halfcheetah-random-v1 \
  --env hopper-medium-v1 \
  --output-dir videos_mp4
```

## Citation

Please use the ORIGINAL D4RL bibtex for citations (do not cite this fork).

## Licenses

Same as upstream D4RL.
