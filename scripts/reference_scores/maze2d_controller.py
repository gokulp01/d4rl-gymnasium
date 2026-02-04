import d4rl
from d4rl.pointmaze import waypoint_controller
from d4rl.pointmaze import maze_model
import numpy as np
import argparse
from d4rl.utils.api_compat import reset_env, step_env
from d4rl.utils.registration import make as make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env_name', type=str, default='maze2d-umaze-v0', help='Maze type. small or default')
    parser.add_argument('--num_episodes', type=int, default=100, help='Num samples to collect')
    args = parser.parse_args()

    env = make_env(args.env_name)
    env.seed(0)
    np.random.seed(0)
    controller = waypoint_controller.WaypointController(env.str_maze_spec)

    ravg = []
    for _ in range(args.num_episodes):
        s = reset_env(env)
        returns = 0
        for t in range(env._max_episode_steps):
            position = s[0:2]
            velocity = s[2:4]
            act, done = controller.get_action(position, velocity, env.get_target())
            s, rew, _, _ = step_env(env, act)
            returns += rew
        ravg.append(returns)
    print(args.env_name, 'returns', np.mean(ravg))


if __name__ == "__main__":
    main()
