"""Plot paired success estimates and selected planning trajectories."""

import csv
from pathlib import Path

import numpy as np

from .protocol import ARMS, HAND_TOLERANCE, OBJECT_TOLERANCE, TASKS

ARM_LABELS = dict(zip(ARMS, ("Expert", "Expert + IDM", "Excitation", "Excitation + IDM")))


def plot_comparison(output, series, xlabel, shade_idm=False):
    import matplotlib.pyplot as plt

    tasks = list(dict.fromkeys(row["task"] for data in series for row in data))
    if not tasks:
        raise ValueError("The selected contrasts have no plotted rows.")
    figure, axes = plt.subplots(1, len(tasks), squeeze=False, figsize=(4 * len(tasks), 3.5))
    for task, axis in zip(tasks, axes[0], strict=True):
        metrics = dict.fromkeys(row["metric"] for data in series for row in data if row["task"] == task)
        if shade_idm:
            by_metric = {metric: {row["x"]: row["estimate"] for data in series for row in data
                                 if row["task"] == task and row["metric"] == metric}
                         for metric in ("excitation", "joint")}
            shared = sorted(by_metric["excitation"].keys() & by_metric["joint"].keys())
            axis.fill_between(shared, [by_metric["excitation"][x] for x in shared],
                              [by_metric["joint"][x] for x in shared], alpha=0.15)
        for label in metrics:
            points = sorted((row["x"], row["estimate"], row["low"], row["high"])
                            for data in series for row in data
                            if row["task"] == task and row["metric"] == label)
            x, center, low, high = np.asarray(points).T
            axis.errorbar(x, center, yerr=[center-low, high-center], marker="o", label=label)
        axis.set(title=task.replace("-", " ").title(), xlabel=xlabel, ylabel="Success or difference (points)")
        axis.legend()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def read_plot_series(path, x, metrics, task=None):
    with Path(path).open() as source:
        return [{**row, "x": x, **{name: float(row[name]) for name in ("estimate", "low", "high")}}
                for row in csv.DictReader(source) if row["split"] == "shifted"
                and row["metric"] in metrics and row["low"] and row["high"]
                and (task is None or row["task"] == task)]


def plot_responses(path, output):
    import matplotlib.pyplot as plt

    with path.open() as stream:
        data = {(row["task"], row["arm"], row["metric"]):
                [float(row[name]) for name in ("estimate", "low", "high")]
                for row in csv.DictReader(stream)
                if row["split"] == "shifted" and row["cohort"] == "pooled"}
    figure, axes = plt.subplots(1, 3, figsize=(9, 3))
    x = np.arange(len(TASKS))
    definitions = (("ratio", "Magnitude ratio", 1, 1),
                   ("cosine", "Direction cosine", 1, None),
                   ("hit", "Best candidate (%)", 100, 100/32))
    for axis, (metric, label, scale, baseline) in zip(axes, definitions, strict=True):
        for j, arm in enumerate(ARMS):
            point, low, high = np.asarray([data[task, arm, metric] for task in TASKS]).T * scale
            axis.errorbar(x+(j-1.5)*0.17, point, yerr=[point-low, high-point],
                          fmt="o", capsize=2, label=ARM_LABELS[arm])
        if baseline is not None:
            axis.axhline(baseline, linestyle="--", color="grey")
        axis.set_title(label)
        axis.set_xticks(x, [task.capitalize() for task in TASKS], rotation=40, ha="right")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4)
    figure.subplots_adjust(top=0.76, bottom=0.28, wspace=0.32)
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def plot_collection(sources, output):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(5, 4))
    for label, path in sources:
        with path.open() as stream:
            data = {(row["task"], row["split"]): tuple(float(row[k]) for k in ("estimate", "low", "high"))
                    for row in csv.DictReader(stream) if row["metric"] == "relative-to-joint"}
        tasks = dict.fromkeys(task for task, _ in data)
        for index, task in enumerate(tasks):
            x, xlow, xhigh = data[task, "shifted"]
            y, ylow, yhigh = data[task, "base"]
            axis.errorbar(x, y, xerr=[[x-xlow], [xhigh-x]], yerr=[[y-ylow], [yhigh-y]],
                          fmt="o", label=label if index == 0 else None)
            axis.annotate(task.capitalize(), (x, y), xytext=(3, 3), textcoords="offset points")
    axis.axhline(0, linestyle="--", color="grey", linewidth=0.8)
    axis.axvline(0, linestyle="--", color="grey", linewidth=0.8)
    axis.scatter(0, 0, marker="*", label="Excitation + IDM", zorder=3)
    axis.set(xlabel="Shifted-goal success difference (points)", ylabel="Base success difference (points)")
    axis.legend()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def plot_auxiliary(summary, output):
    import matplotlib.pyplot as plt

    with summary.open() as stream:
        estimates = {(r["metric"], r["split"]): float(r["estimate"])
                     for r in csv.DictReader(stream) if r["task"] == "window"}
    variants = ("excitation", "film", "pixel-reconstruction", "centered-sigreg", "excitation-idm")
    labels = ("Excitation", "+ FiLM", "+ Pixel reconstruction", "+ Centered SIGReg", "+ IDM")
    figure, axis = plt.subplots(figsize=(7, 3))
    x = np.arange(len(variants))
    for dx, split, label in ((-0.18, "base", "Base goals"), (0.18, "shifted", "Shifted goals")):
        bars = axis.bar(x + dx, [estimates[name, split] for name in variants], 0.36, label=label)
        axis.bar_label(bars, fmt="%.1f")
    axis.set_xticks(x, labels, rotation=15, ha="right")
    axis.set(ylabel="Planning success (%)", ylim=(0, 108))
    axis.legend()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)

class SideCamera:
    def __init__(self, task, pairs, test, pair):
        import h5py
        import mujoco

        from .protocol import make_environment
        from .pairs import set_goal_state

        with np.load(pairs, allow_pickle=False) as panel:
            goal_row = int(panel["grow"][pair])
            state = panel["goal_state"][pair] if "goal_state" in panel else None
            hand, obj = panel["goal_hand"][pair], panel["goal_obj"][pair]
        if state is None:
            if test is None:
                raise ValueError("This panel requires the matching test HDF5.")
            with h5py.File(test, "r") as data:
                state = data["state"][goal_row]
        self.goal = make_environment(task, renderer=False)
        set_goal_state(self.goal, state, hand, obj)
        self.renderers = {}
        self.camera = mujoco.MjvCamera()
        plan_camera = self.goal.cam
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = plan_camera.lookat
        self.camera.distance = plan_camera.distance
        self.camera.azimuth = (plan_camera.azimuth + 90) % 360
        self.camera.elevation = -25.0

    def render(self, env):
        import mujoco

        key = id(env.m)
        if key not in self.renderers:
            self.renderers[key] = mujoco.Renderer(env.m, 400, 400)
        renderer = self.renderers[key]
        renderer.update_scene(env.d, camera=self.camera)
        return renderer.render().copy()

    def close(self):
        for renderer in self.renderers.values():
            renderer.close()


def case_trace(task, checkpoint, scaler, proposal, pairs, test, output, pair, device, camera="plan"):
    from .evaluate import evaluate

    output.mkdir(parents=True, exist_ok=False)
    frames = []
    goals = []
    distance = []
    side = SideCamera(task, pairs, test, pair) if camera == "side" else None

    def trace(step, pixels, hand, obj, envs):
        if step == "goals":
            goals.append(side.render(side.goal) if side else pixels[0].copy())
        else:
            if step % 10 == 0:
                frames.append(side.render(envs[0]) if side else pixels[0].copy())
            distance.append((hand[0], obj[0]))

    # A single trajectory uses the RNG seed of the original 50-pair batch.
    seed = 42 + (pair // 50) * 50 - pair
    try:
        evaluate(task, checkpoint, scaler, proposal, pairs, test, output / "results.jsonl",
                 device=device, batch=1, seed=seed, case=pair, trace=trace)
    finally:
        if side is not None:
            side.close()
    np.savez(output / "trajectory.npz", goal=goals[0], frames=np.stack(frames), distance=np.asarray(distance),
             pair=np.int64(pair), task=task)


def plot_case(trajectories, output):
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(12, 2 * len(trajectories)))
    grid = figure.add_gridspec(len(trajectories), 9)
    curves = figure.add_subplot(grid[:, 7:])
    identity = None
    for idx, (arm, path) in enumerate(trajectories):
        with np.load(path, allow_pickle=False) as data:
            selected = (str(data["task"]), int(data["pair"]))
            if identity is not None and selected != identity:
                raise ValueError("Use the same frozen evaluation pair for every arm.")
            identity = selected
            last = data["distance"][-1]
            for col, frame in enumerate([*data["frames"], data["goal"]]):
                axis = figure.add_subplot(grid[idx, col])
                axis.imshow(frame)
                axis.set_xticks([])
                axis.set_yticks([])
                if idx == 0:
                    axis.set_title("Goal" if col == 6 else "Start" if col == 0 else str(col * 10))
                if col == 0:
                    axis.set_ylabel(ARM_LABELS[arm])
                if col == 5 and (last <= (HAND_TOLERANCE, OBJECT_TOLERANCE[selected[0]])).all():
                    for spine in axis.spines.values():
                        spine.set_color("#b13b37")
                        spine.set_linewidth(2)
            curves.plot(data["distance"].max(axis=1), label=ARM_LABELS[arm])
    curves.axhline(HAND_TOLERANCE, linestyle="--", color="grey")
    curves.set(xlabel="Planning step", ylabel="Goal error (m)")
    curves.legend()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)
