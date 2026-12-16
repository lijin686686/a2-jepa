"""Frozen evaluation pairs sampled from held-out scripted rollouts."""

import numpy as np

from .protocol import HAND_TOLERANCE, OBJECT_TOLERANCE

FRAME_GAP = 25


def success(task, hand, obj, goal_hand, goal_obj):
    return (
        (np.linalg.norm(hand - goal_hand, axis=-1) <= HAND_TOLERANCE)
        & (np.linalg.norm(obj - goal_obj, axis=-1) <= OBJECT_TOLERANCE[task])
    )


def select_pairs(task, hand, obj, state, lengths, count):
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    selected = []
    for episode, length in enumerate(lengths):
        rng = np.random.default_rng([777, episode])
        for _ in range(50):
            step = int(rng.integers(0, length - FRAME_GAP))
            row = offsets[episode] + step
            goal = row + FRAME_GAP
            if not success(task, hand[row], obj[row], hand[goal], obj[goal]):
                selected.append((episode, step, row, goal))
                break
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Found {len(selected)} eligible pairs. Requested {count}.")
    episode, step, row, goal = np.asarray(selected).T
    return dict(
        ep=episode, t=step, row=row, grow=goal, start_state=state[row],
        start_hand=hand[row], start_obj=obj[row], goal_hand=hand[goal], goal_obj=obj[goal],
    )


def generate(task, dataset, output, count):
    import h5py

    with h5py.File(dataset, "r") as source:
        args = [source[key][:] for key in ("hand", "obj", "state", "ep_len")]
    pair = select_pairs(task, *args, count)
    goals = args[2][pair["grow"]]
    if not np.isfinite(goals).all() or not np.any(goals != 0, axis=1).all():
        raise ValueError("The held-out dataset contains missing simulator goal states.")
    np.savez(output, **pair, goal_state=goals)


def set_goal_state(environment, state, hand, obj):
    if not np.isfinite(state).all() or not np.any(state):
        raise ValueError("The evaluation pair contains an invalid simulator goal state.")
    environment.set_state(state)
    if (not np.allclose(environment.hand(), hand, atol=2e-7, rtol=0)
        or not np.allclose(environment.obj(), obj, atol=2e-7, rtol=0)):
        raise ValueError("The restored goal state differs from its hand or object target.")


def goal_images(panel, source, renderer):
    if source is not None:
        return np.stack([source["pixels"][int(row)] for row in panel["grow"]])
    if "goal_state" not in panel:
        raise ValueError("Supply a test HDF5 for panels recorded without goal states.")
    images = []
    for state, hand, obj in zip(panel["goal_state"], panel["goal_hand"], panel["goal_obj"], strict=True):
        set_goal_state(renderer, state, hand, obj)
        images.append(renderer.render())
    return np.stack(images)
