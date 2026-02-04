"""
A quick script to run a sanity check on all environments.
"""
import d4rl
import numpy as np
from d4rl.utils.api_compat import reset_env, step_env
from d4rl.utils.env_list import ENVS
from d4rl.utils.registration import make as make_env

if __name__ == '__main__':
    for env_name in ENVS:
        print('Checking', env_name)
        try:
            env = make_env(env_name)
        except Exception as e:
            print(e)
            continue
        dset = env.get_dataset()
        print('\t Max episode steps:', env._max_episode_steps)
        print('\t',dset['observations'].shape, dset['actions'].shape)
        assert 'observations' in dset, 'Observations not in dataset'
        assert 'actions' in dset, 'Actions not in dataset'
        assert 'rewards' in dset, 'Rewards not in dataset'
        assert 'terminals' in dset, 'Terminals not in dataset'
        N = dset['observations'].shape[0]
        print('\t %d samples' % N)
        assert dset['actions'].shape[0] == N, 'Action number does not match (%d vs %d)' % (dset['actions'].shape[0], N)
        assert dset['rewards'].shape[0] == N, 'Reward number does not match (%d vs %d)' % (dset['rewards'].shape[0], N)
        assert dset['terminals'].shape[0] == N, 'Terminals number does not match (%d vs %d)' % (dset['terminals'].shape[0], N)
        orig_terminals = np.sum(dset['terminals'])
        print('\t num terminals: %d' % np.sum(dset['terminals']))

        reset_env(env)
        step_env(env, env.action_space.sample())
        score = env.get_normalized_score(0.0)

        dset = d4rl.qlearning_dataset(env, dataset=dset)
        assert 'observations' in dset, 'Observations not in dataset'
        assert 'next_observations' in dset, 'Observations not in dataset'
        assert 'actions' in dset, 'Actions not in dataset'
        assert 'rewards' in dset, 'Rewards not in dataset'
        assert 'terminals' in dset, 'Terminals not in dataset'
        N = dset['observations'].shape[0]
        print('\t %d samples' % N)
        assert dset['next_observations'].shape[0] == N, 'NextObs number does not match (%d vs %d)' % (dset['actions'].shape[0], N)
        assert dset['actions'].shape[0] == N, 'Action number does not match (%d vs %d)' % (dset['actions'].shape[0], N)
        assert dset['rewards'].shape[0] == N, 'Reward number does not match (%d vs %d)' % (dset['rewards'].shape[0], N)
        assert dset['terminals'].shape[0] == N, 'Terminals number does not match (%d vs %d)' % (dset['terminals'].shape[0], N)
        print('\t num terminals: %d' % np.sum(dset['terminals']))
        assert orig_terminals == np.sum(dset['terminals']), 'Qlearining terminals doesnt match original terminals'
