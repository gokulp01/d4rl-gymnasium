def randn(rng, *shape):
    try:
        return rng.randn(*shape)
    except AttributeError:
        return rng.standard_normal(size=shape)
