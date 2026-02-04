"""
Generate "minimum" reference scores by averaging the score for a random
policy over 100 episodes.
"""
import d4rl
import argparse 
import numpy as np
from d4rl.utils.api_compat import reset_env, step_env
from d4rl.utils.registration import make as make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env_name', default='', help='Environment Name')
    parser.add_argument('--num_episodes', type=int, default=100)
    args = parser.parse_args()

    env = make_env(args.env_name)
    env.seed(0)
    try:
        env.action_space.seed(0)
    except:
        pass

    ravg = []
    for n in range(args.num_episodes):
        reset_env(env)
        returns = 0
        for t in range(env._max_episode_steps):
            action = env.action_space.sample()
            _, rew, done, info = step_env(env, action)
            returns += rew
            if done:
                break
        ravg.append(returns)
    print('%s Average returns (%d ep): %f' % (args.env_name, args.num_episodes, np.mean(ravg)))

if __name__ == "__main__":
    main()
