"""
This script runs rollouts on the OPE policies
using the ONNX runtime and averages the returns.
"""
import d4rl
import sys
import onnx
import onnxruntime as ort
import numpy as np
import argparse
from d4rl.utils.api_compat import reset_env, step_env
from d4rl.utils.registration import make as make_env

parser = argparse.ArgumentParser()
parser.add_argument('policy', type=str, help='ONNX policy file. i.e. cheetah.sampler.onnx')
parser.add_argument('env_name', type=str, help='Env name')
parser.add_argument('--num_rollouts', type=int, default=10, help='Number of rollouts to run.')
args = parser.parse_args()

env = make_env(args.env_name)

policy = ort.InferenceSession(args.policy)

all_returns = []
for _ in range(args.num_rollouts):
    s = reset_env(env)
    returns = 0
    for t in range(env._max_episode_steps):
        obs_input = np.expand_dims(s, axis=0).astype(np.float32)
        noise_input = np.random.randn(1, env.action_space.shape[0]).astype(np.float32)
        action, _, _ = policy.run(None, {'observations': obs_input, 'noise': noise_input})
        s, r, d, _ = step_env(env, action)
        returns +=  r
    print(returns, end='\r')
    all_returns.append(returns)
print(args.env_name, ':', np.mean(returns))
