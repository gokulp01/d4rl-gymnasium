try:
    import mujoco
except Exception:  # pragma: no cover - optional dependency
    mujoco = None


class _SimWrapper:
    def __init__(self, model, data):
        self.model = model
        self.data = data

    def forward(self):
        if mujoco is None:
            return
        mujoco.mj_forward(self.model, self.data)


def ensure_sim(env):
    if getattr(env, "sim", None) is None:
        env.sim = _SimWrapper(env.model, env.data)
