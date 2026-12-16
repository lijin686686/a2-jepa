"""Task, goal, and training-arm names used by the experiment commands."""

TASKS = ("push", "drawer", "pick-place", "plate-slide", "bin-pick", "window", "door-lock")
SPLITS = ("base", "effector-only", "object-reverse")
ARMS = {
    "expert": ("expert", 0),
    "expert-idm": ("expert", 30),
    "excitation": ("excitation", 0),
    "excitation-idm": ("excitation", 30),
}
TRAINING_SEEDS = (3072, 3073, 3074, 3075, 3076)
TEST_SEEDS = dict(zip(SPLITS, (9100000, 9200000, 9300000)))
EPISODE_LENGTHS = dict(zip(TASKS, (100, 100, 150, 100, 150, 100, 100)))
ACTION_DIMS = dict(zip(TASKS, (4, 3, 4, 3, 4, 3, 3)))
OBJECT_TOLERANCE = dict(zip(TASKS, (0.03, 0.02, 0.03, 0.03, 0.03, 0.02, 0.02)))
HAND_TOLERANCE = 0.05
OPEN_LOOP_TASKS = ("push", "drawer", "window")
SHUFFLE_INDEX = dict(zip(OPEN_LOOP_TASKS, (0, 1, 10)))
OU_TASKS = (*OPEN_LOOP_TASKS, "pick-place", "bin-pick")
IMAGE_SIZE = 224
DOSES = {
    "push": dict(low=0.5, middle=0.75, standard=1.0, high=1.5),
    "plate-slide": dict(low=0.5, middle=0.846875, standard=1.0, high=1.5),
    "window": dict(low=0.4375, middle=0.671875, standard=1.0, high=1.5),
}


def make_environment(task, renderer=True):
    if task in ("push", "drawer"):
        from .push_drawer import MW

        return MW(task, renderer)
    from .paired_tasks import PairedTask

    return PairedTask(task, renderer)


def scripted_episode(env, split, rng, sigma=None, render=True):
    if env.task in ("push", "drawer"):
        from .push_drawer import run_episode
    else:
        from .paired_tasks import run_episode
    return run_episode(env, split, rng, sigma=sigma, render=render)
