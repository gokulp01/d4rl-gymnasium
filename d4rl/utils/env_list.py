ENVS = []

for agent in ["halfcheetah", "hopper", "walker2d", "ant"]:
    for dataset in ["random", "medium", "expert", "medium-replay", "full-replay", "medium-expert"]:
        ENVS.append(f"{agent}-{dataset}-v1")

for agent in ["door", "pen", "relocate", "hammer"]:
    for dataset in ["expert", "cloned", "human"]:
        ENVS.append(f"{agent}-{dataset}-v1")

ENVS.extend([
    "maze2d-open-v0",
    "maze2d-umaze-v1",
    "maze2d-medium-v1",
    "maze2d-large-v1",
    "maze2d-open-dense-v0",
    "maze2d-umaze-dense-v1",
    "maze2d-medium-dense-v1",
    "maze2d-large-dense-v1",
    "minigrid-fourrooms-v0",
    "minigrid-fourrooms-random-v0",
    "pen-human-v0",
    "pen-cloned-v0",
    "pen-expert-v0",
    "hammer-human-v0",
    "hammer-cloned-v0",
    "hammer-expert-v0",
    "relocate-human-v0",
    "relocate-cloned-v0",
    "relocate-expert-v0",
    "door-human-v0",
    "door-cloned-v0",
    "door-expert-v0",
    "antmaze-umaze-v0",
    "antmaze-umaze-diverse-v0",
    "antmaze-medium-play-v0",
    "antmaze-medium-diverse-v0",
    "antmaze-large-play-v0",
    "antmaze-large-diverse-v0",
    "mini-kitchen-microwave-kettle-light-slider-v0",
    "kitchen-microwave-kettle-light-slider-v0",
    "kitchen-microwave-kettle-bottomburner-light-v0",
])

BULLET_ENVS = [
    "bullet-halfcheetah-random-v0",
    "bullet-halfcheetah-medium-v0",
    "bullet-halfcheetah-expert-v0",
    "bullet-halfcheetah-medium-replay-v0",
    "bullet-halfcheetah-medium-expert-v0",
    "bullet-walker2d-random-v0",
    "bullet-walker2d-medium-v0",
    "bullet-walker2d-expert-v0",
    "bullet-walker2d-medium-replay-v0",
    "bullet-walker2d-medium-expert-v0",
    "bullet-hopper-random-v0",
    "bullet-hopper-medium-v0",
    "bullet-hopper-expert-v0",
    "bullet-hopper-medium-replay-v0",
    "bullet-hopper-medium-expert-v0",
    "bullet-ant-random-v0",
    "bullet-ant-medium-v0",
    "bullet-ant-expert-v0",
    "bullet-ant-medium-replay-v0",
    "bullet-ant-medium-expert-v0",
    "bullet-maze2d-open-v0",
    "bullet-maze2d-umaze-v0",
    "bullet-maze2d-medium-v0",
    "bullet-maze2d-large-v0",
]

ALL_ENVS = ENVS + BULLET_ENVS
