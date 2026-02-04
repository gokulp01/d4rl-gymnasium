def reset_env(env, seed=None, options=None):
    try:
        result = env.reset(seed=seed, options=options)
    except TypeError:
        if seed is not None:
            try:
                env.seed(seed)
            except Exception:
                pass
        try:
            result = env.reset()
        except TypeError:
            # Some older envs don't accept seed/options even with None defaults.
            result = env.unwrapped.reset()
    if isinstance(result, tuple) and len(result) == 2:
        obs, _info = result
        return obs
    return result


def step_env(env, action):
    result = env.step(action)
    if isinstance(result, tuple) and len(result) == 5:
        obs, reward, terminated, truncated, info = result
        done = terminated or truncated
        return obs, reward, done, info
    obs, reward, done, info = result
    return obs, reward, done, info
