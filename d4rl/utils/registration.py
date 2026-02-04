import inspect

import gymnasium as gym
from gymnasium.envs.registration import register as _register


def _filter_kwargs(fn, kwargs):
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return kwargs
    return {key: value for key, value in kwargs.items() if key in params}


def _default_kwargs(fn):
    defaults = {}
    filtered = _filter_kwargs(fn, {"apply_api_compatibility": True, "disable_env_checker": True})
    defaults.update(filtered)
    return defaults


_REGISTER_DEFAULTS = _default_kwargs(_register)
_MAKE_DEFAULTS = _default_kwargs(gym.make)


def register(*args, **kwargs):
    for key, value in _REGISTER_DEFAULTS.items():
        kwargs.setdefault(key, value)
    return _register(*args, **kwargs)


def make(env_id, **kwargs):
    merged = dict(_MAKE_DEFAULTS)
    merged.update(kwargs)
    return gym.make(env_id, **_filter_kwargs(gym.make, merged))
