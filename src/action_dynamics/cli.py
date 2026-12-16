"""Command-line interface for the experiment workflows."""

import argparse
import json
from pathlib import Path

from .protocol import ACTION_DIMS, ARMS, SPLITS, TASKS, TEST_SEEDS, TRAINING_SEEDS


def collect_command(args):
    from .collect import collect

    seed = args.seed if args.seed is not None else (
        TEST_SEEDS[args.split] if args.test else (1001500 if args.source == "ou" else 1000000)
    )
    episodes = args.episodes if args.episodes is not None else (
        400 if args.test else (1500 if args.source == "ou" else 3000)
    )
    sigma = args.sigma
    if args.dose is not None:
        from .protocol import DOSES

        if args.source != "excitation" or args.task not in DOSES or args.sigma is not None:
            raise ValueError("Named doses require a dose-sweep task and the reference noise vector.")
        args.dose_scale = DOSES[args.task][args.dose]
    if args.source == "excitation" and sigma is None:
        if args.expert_scaler:
            scale = json.loads(args.expert_scaler.read_text())["std"]
            sigma = [1.5 * value * args.dose_scale for value in scale]
        else:
            scale = json.loads(Path(__file__).with_name("noise.json").read_text())[args.task]
            sigma = [value * args.dose_scale for value in scale]
    if sigma is not None and len(sigma) != ACTION_DIMS[args.task]:
        raise ValueError("Provide one noise scale per action dimension.")
    collect(args.task, args.source, args.split, episodes, seed, args.output, sigma=sigma,
            workers=args.workers, render=not args.states_only, replay=args.replay)


def train_command(args):
    from .train import train

    weight = ARMS[args.arm][1] if args.idm_weight is None else args.idm_weight
    fork_weight = None
    if args.forks is not None:
        from .forking import FORK_WEIGHTS

        fork_weight = FORK_WEIGHTS[args.task]
    workers = args.workers if args.workers is not None else (5 if args.task in ("push", "drawer") else 6)
    train(args.dataset, args.output, args.seed, weight, workers, epochs=args.epochs,
          sigreg_weight=args.sigreg_weight, pixel_device=args.pixel_device, device=args.device,
          batch_size=args.batch_size, limit_batches=args.limit_batches, init_seed=args.init_seed,
          idm_blocks=args.idm_blocks, episode_prefix=args.episode_prefix,
          updates_per_epoch=args.updates_per_epoch, auxiliary=args.auxiliary,
          forks=args.forks, fork_weight=fork_weight)


def evaluate_command(args):
    from .evaluate import evaluate

    count = args.first
    optimizer = getattr(args, "optimizer", None)
    if optimizer is not None and count is None:
        count = 100
    evaluate(args.task, args.checkpoint, args.scaler, args.proposal, args.pairs, evaluation_test(args),
             args.output, batch=args.batch, seed=args.seed, device=args.device, first=count,
             optimizer=optimizer, replan=args.replan)


def add_evaluation_paths(parser):
    parser.add_argument("legacy_test", type=Path, nargs="?", help=argparse.SUPPRESS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--test", type=Path, help="Use goal pixels from a matching test HDF5.")


def evaluation_test(args):
    if args.test is not None and args.legacy_test is not None:
        raise ValueError("Provide the optional test HDF5 once.")
    return args.test if args.test is not None else args.legacy_test


def run_command(args):
    import numpy as np
    from .collect import collect
    from .pairs import generate
    from .scaler import write_scaler

    config = json.loads(args.config.read_text())
    chosen_arms = args.arm or config["arms"]
    task, root = args.task, args.output
    root.mkdir(parents=True, exist_ok=True)
    data = root / "datasets" / task
    data.mkdir(parents=True, exist_ok=True)
    sigmas = json.loads(Path(__file__).with_name("noise.json").read_text())
    for source in sorted({ARMS[arm][0] for arm in chosen_arms} | {"excitation"}):
        dataset = data / f"{source}.h5"
        sigma = sigmas[task] if source == "excitation" else None
        if not dataset.exists():
            collect(task, source, "base", config["episodes"], config["collection_seed"], dataset,
                    sigma=sigma, workers=args.workers)
        write_scaler(dataset, data / f"{source}.json")
    for split in SPLITS:
        test_dataset = data / f"{split}.h5"
        pair_path = data / f"{split}.npz"
        if args.panels is not None:
            supplied = (args.panels / task / f"{split}.npz").resolve(strict=True)
            if pair_path.exists() and pair_path.read_bytes() != supplied.read_bytes():
                raise ValueError(f"The prepared and supplied panels differ for {task} {split}.")
            if not pair_path.exists():
                pair_path.symlink_to(supplied)
        can_render = False
        if pair_path.exists():
            with np.load(pair_path, allow_pickle=False) as panel:
                can_render = "goal_state" in panel
        if not can_render and not test_dataset.exists():
            collect(task, "expert", split, config["test_episodes"], TEST_SEEDS[split], test_dataset,
                    workers=args.workers)
        if not pair_path.exists():
            generate(task, test_dataset, pair_path, config["pairs"])
    arms = {
        key: {"dataset": ARMS[key][0], "idm_weight": ARMS[key][1]}
        for key in chosen_arms
    }
    if "limit_batches" in config:
        for arm in arms.values():
            arm["limit_batches"] = config["limit_batches"]
    train_and_evaluate(task, args.seed, data, root, arms, "excitation",
                       config["epochs"], config["pairs"])


def compare_command(args):
    config = json.loads(args.config.read_text())
    if args.task not in config["tasks"]:
        raise ValueError("The selected task is outside this comparison.")
    train_and_evaluate(
        args.task, args.seed, args.data, args.output, config["arms"], args.proposal or config["proposal"],
        config.get("epochs", 20), config.get("pairs", 300), config.get("replan"),
    )


def train_and_evaluate(task, seed, data, root, arms, proposal, epochs, count, replan=None):
    from .evaluate import evaluate
    from .train import train

    for arm, spec in arms.items():
        source = spec["dataset"]
        run_dir = root / "checkpoints" / task / str(seed) / arm
        if "checkpoint" in spec:
            run_dir = data / spec["checkpoint"].format(task=task, seed=seed, arm=arm)
        checkpoint = run_dir / f"weights_epoch_{epochs}.pt"
        if not checkpoint.exists():
            if "checkpoint" in spec:
                raise FileNotFoundError(checkpoint)
            train_workers = spec.get("workers", 5 if task in ("push", "drawer") else 6)
            fork_options = {}
            if spec.get("forks"):
                from .forking import FORK_WEIGHTS

                fork_options = dict(forks=data / spec["forks"], fork_weight=FORK_WEIGHTS[task])
            train(
                data / f"{source}.h5", run_dir, seed, spec["idm_weight"], train_workers, epochs,
                sigreg_weight=spec.get("sigreg_weight", 0.09),
                limit_batches=spec.get("limit_batches"),
                idm_blocks=spec.get("idm_blocks", 1),
                episode_prefix=spec.get("episode_prefix"),
                updates_per_epoch=spec.get("updates_per_epoch"),
                auxiliary=spec.get("auxiliary", "standard"),
                **fork_options,
            )
        model_scaler = (run_dir / "planning_scaler.json" if spec.get("episode_prefix")
                        else data / f"{source}.json")
        for split in SPLITS:
            output = root / "results" / task / str(seed) / arm / f"{split}.jsonl"
            if output.exists():
                from .statistics import read_results

                read_results(output, count)
            else:
                proposal_name = spec.get("proposal", proposal)
                test = data / f"{split}.h5"
                evaluate(task, checkpoint, model_scaler, data / f"{proposal_name}.json",
                         data / f"{split}.npz", test if test.is_file() else None,
                         output, first=count, replan=replan)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)

    def command(name, help, handler, task=False):
        sub = commands.add_parser(name, help=help)
        sub.set_defaults(handler=handler)
        if task:
            sub.add_argument("task", choices=TASKS)
        return sub

    c = command("collect", "Collect simulator episodes", collect_command, task=True)
    c.add_argument("source", choices=("expert", "excitation", "ou", "shuffled"))
    c.add_argument("output", type=Path)
    c.add_argument("--split", choices=SPLITS, default="base")
    c.add_argument("--test", action="store_true", help="Use the held-out script for the requested split.")
    c.add_argument("--episodes", type=int)
    c.add_argument("--seed", type=int)
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--sigma", type=float, nargs="+")
    c.add_argument("--dose-scale", type=float, default=1.0)
    c.add_argument("--dose", choices=("low", "middle", "standard", "high"))
    c.add_argument("--expert-scaler", type=Path)
    c.add_argument("--replay", type=Path)
    c.add_argument("--states-only", action="store_true")

    def pairs_handler(a):
        from .pairs import generate

        generate(a.task, a.dataset, a.output, a.count)

    p = command("pairs", "Freeze start-goal pairs from held-out episodes", pairs_handler, task=True)
    p.add_argument("dataset", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=300)

    def scaler_handler(a):
        from .scaler import write_scaler

        write_scaler(a.dataset, a.output)

    s = command("scaler", "Compute action statistics for planning", scaler_handler)
    s.add_argument("dataset", type=Path)
    s.add_argument("output", type=Path)

    def mix_handler(a):
        from .mix import mix

        segments = [spec.rsplit(":", 2) for spec in a.episodes]
        mix(a.output, [(path, int(start), int(stop)) for path, start, stop in segments], a.dart)

    m = command("mix", "Combine episode ranges or relabel expert commands for DART", mix_handler)
    m.add_argument("output", type=Path)
    m.add_argument("episodes", nargs="+", help="Each source has the form DATASET:START:STOP.")
    m.add_argument("--dart", action="store_true")

    t = command("train", "Train LeWM with optional inverse dynamics", train_command, task=True)
    t.add_argument("arm", choices=ARMS)
    t.add_argument("dataset", type=Path)
    t.add_argument("output", type=Path)
    t.add_argument("--seed", type=int, default=3072)
    t.add_argument("--workers", type=int)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--idm-weight", type=float)
    t.add_argument("--sigreg-weight", type=float, default=0.09)
    t.add_argument("--pixel-device", choices=("cpu", "accelerator"), default="accelerator")
    t.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--idm-blocks", type=int, choices=(1, 3), default=1)
    t.add_argument("--episode-prefix", type=int, choices=(750, 1500))
    t.add_argument("--updates-per-epoch", type=int)
    t.add_argument("--auxiliary", choices=("standard", "centered-sigreg", "pixel-reconstruction", "film"),
                   default="standard")
    t.add_argument("--init-seed", type=int, help="Optional model initialization seed, independent of data order.")
    t.add_argument("--limit-batches", type=int, help="Limit train and validation batches for a smoke run.")
    t.add_argument("--forks", type=Path, help="Paired branch data for the fixed-budget forking arm.")

    for name in ("evaluate", "optimize"):
        e = command(name, "Evaluate a checkpoint with CEM" if name == "evaluate" else "Compare MPC optimizers",
                    evaluate_command, task=True)
        if name == "optimize":
            e.add_argument("optimizer", choices=("cem", "icem", "mppi", "gbp", "hybrid"))
        for field in ("checkpoint", "scaler", "proposal", "pairs"):
            e.add_argument(field, type=Path)
        add_evaluation_paths(e)
        e.add_argument("--batch", type=int)
        e.add_argument("--first", type=int)
        e.add_argument("--seed", type=int, default=42)
        e.add_argument("--device", default="cuda")
        e.add_argument("--replan", type=int, nargs=2, metavar=("HORIZON", "INTERVAL"))

    def random_handler(a):
        from .evaluate import random_actions

        random_actions(a.task, a.split, a.pairs, a.output, a.seed)

    f = command("random", "Evaluate uniformly random physical actions", random_handler, task=True)
    f.add_argument("split", choices=SPLITS)
    f.add_argument("pairs", type=Path)
    f.add_argument("output", type=Path)
    f.add_argument("--seed", type=int, default=3072)

    def fixed_start_handler(a):
        from .fixed_start import fixed_start

        fixed_start(a.task, a.expert, a.excitation, a.output, a.roots)

    x = command("fixed-start", "Collect matched branches from restored expert states", fixed_start_handler, task=True)
    x.add_argument("expert", type=Path)
    x.add_argument("excitation", type=Path)
    x.add_argument("output", type=Path)
    x.add_argument("--roots", type=int, default=60000)

    def dose_handler(a):
        from .ablation import excitation_dose

        print(json.dumps(excitation_dose(a.dataset), indent=2))

    d = command("dose", "Measure realized excitation dose from executed and expert actions", dose_handler)
    d.add_argument("dataset", type=Path)

    def variance_handler(a):
        from .conditional_variance import conditional_variance

        result = conditional_variance(
            a.task, a.source, a.dataset, a.expert, a.scaler, a.workers,
            a.integrate_noise, a.neighbor_backend,
        )
        a.output.write_text(json.dumps(result, indent=2) + "\n")

    v = command("conditional-variance", "Estimate conditional action variance", variance_handler, task=True)
    v.add_argument("source", choices=("expert", "excitation", "ou-mix", "shuffled", "dart",
                                       "dose-low", "dose-middle", "dose-high"))
    for name in ("dataset", "expert", "scaler", "output"):
        v.add_argument(name, type=Path)
    v.add_argument("--workers", type=int, default=1)
    v.add_argument("--integrate-noise", action="store_true")
    v.add_argument("--neighbor-backend", choices=("tree", "gemm"), default="tree")

    def freeze_handler(a):
        from .frozen_encoder import fit

        fit(a.checkpoint, a.dataset, a.seed, a.output, smoke=a.smoke)

    f = command("freeze-encoder", "Fit a new predictor on frozen projected representations", freeze_handler)
    for name in ("checkpoint", "dataset", "output"):
        f.add_argument(name, type=Path)
    f.add_argument("--seed", type=int, default=3072)
    f.add_argument("--smoke", action="store_true")

    def probe_handler(a):
        from .representation_probe import probe

        probe(a.task, a.checkpoint, a.tests, a.output, a.device, a.batch)

    p = command("probe", "Fit episode-held-out representation probes", probe_handler, task=True)
    for name in ("checkpoint", "tests", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=128)

    def probes_handler(a):
        from .representation_probe import summarize_probes

        summarize_probes(a.results, a.output)

    p = command("summarize-probes", "Compute paired probe scores and intervals", probes_handler)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)

    def case_handler(a):
        from .figures import case_trace

        case_trace(a.task, a.checkpoint, a.scaler, a.proposal, a.pairs, evaluation_test(a),
                   a.output, a.pair, a.device, a.camera)

    c = command("case-rollout", "Record one frozen planning pair using its reference batch seed", case_handler, task=True)
    for name in ("checkpoint", "scaler", "proposal", "pairs"):
        c.add_argument(name, type=Path)
    add_evaluation_paths(c)
    c.add_argument("--pair", type=int, required=True)
    c.add_argument("--device", default="cuda")
    c.add_argument("--camera", choices=("plan", "side"), default="plan")

    def plot_case_handler(a):
        from .figures import plot_case

        trajectories = [(arm, Path(filename)) for arm, filename in map(lambda x: x.split("=", 1), a.trajectory)]
        plot_case(trajectories, a.output)

    p = command("plot-case", "Plot frames and goal errors for matched rollouts", plot_case_handler)
    p.add_argument("output", type=Path)
    p.add_argument("trajectory", nargs="+", metavar="ARM=TRAJECTORY")

    def plot_comparison_handler(a):
        from .figures import plot_comparison, read_plot_series

        series = []
        for source in a.series:
            position, path = source.split("=", 1)
            task, separator, x = position.rpartition("@")
            series.append(read_plot_series(path, float(x), a.metric, task=task if separator else None))
        plot_comparison(a.output, series, a.xlabel, shade_idm=a.shade_idm)

    p = command("plot-comparison", "Plot shifted-goal success or effects across settings", plot_comparison_handler)
    p.add_argument("output", type=Path)
    p.add_argument("series", nargs="+", metavar="[TASK@]X=CSV")
    p.add_argument("--metric", action="append", required=True)
    p.add_argument("--xlabel", required=True)
    p.add_argument("--shade-idm", action="store_true", help="Shade between the excitation and joint curves.")

    def plot_collection_handler(a):
        from .figures import plot_collection

        paths = [(label, Path(path)) for label, path in (source.split("=", 1) for source in a.source)]
        plot_collection(paths, a.output)

    p = command("plot-collection", "Plot the matched-budget collection trade-off", plot_collection_handler)
    p.add_argument("output", type=Path)
    p.add_argument("source", nargs="+", metavar="LABEL=CSV")

    def plot_auxiliary_handler(a):
        from .figures import plot_auxiliary

        plot_auxiliary(a.summary, a.output)

    p = command("plot-auxiliary", "Plot the Window auxiliary objectives", plot_auxiliary_handler)
    p.add_argument("summary", type=Path)
    p.add_argument("output", type=Path)

    def candidate_handler(a):
        from .counterfactual import prepare_candidates

        prepare_candidates(a.task, a.pairs, a.tests, a.expert, a.excitation, a.output, roots=a.roots)

    c = command("counterfactual-pool", "Simulate common candidate actions from frozen roots", candidate_handler, task=True)
    for name in ("pairs", "tests", "expert", "excitation", "output"):
        c.add_argument(name, type=Path)
    c.add_argument("--roots", type=int, default=100)

    def responses_handler(a):
        from .counterfactual import score_candidates

        score_candidates(a.checkpoint, a.scaler, a.candidates, a.output, a.device)

    c = command("counterfactual-score", "Measure latent action responses and candidate ranking", responses_handler)
    for name in ("checkpoint", "scaler", "candidates", "output"):
        c.add_argument(name, type=Path)
    c.add_argument("--device", default="cuda")

    def summary_responses_handler(a):
        from .counterfactual import summarize_responses

        summarize_responses(a.results, a.output)

    c = command("summarize-responses", "Bootstrap response metrics over seeds and roots", summary_responses_handler)
    c.add_argument("results", type=Path)
    c.add_argument("output", type=Path)

    def plot_responses_handler(a):
        from .figures import plot_responses

        plot_responses(a.summary, a.output)

    c = command("plot-responses", "Plot action-response and candidate-ranking estimates", plot_responses_handler)
    c.add_argument("summary", type=Path)
    c.add_argument("output", type=Path)

    def baseline_data_handler(a):
        from .baselines import convert

        convert(a.dataset, a.output)

    b = command("baseline-data", "Prepare RGB and action arrays for external models", baseline_data_handler)
    b.add_argument("dataset", type=Path)
    b.add_argument("output", type=Path)

    def baseline_train_handler(a):
        from .baselines import train_baseline

        train_baseline(a.model, a.task, a.dataset, a.scaler, a.output, a.seed,
                       a.steps, a.idm_weight, a.device)

    b = command("baseline-train", "Train a PLDM or DreamerV3 baseline", baseline_train_handler, task=True)
    b.add_argument("model", choices=("pldm", "dreamer"))
    for name in ("dataset", "scaler", "output"):
        b.add_argument(name, type=Path)
    b.add_argument("--seed", type=int, default=3072)
    b.add_argument("--steps", type=int)
    b.add_argument("--idm-weight", type=float)
    b.add_argument("--device", default="cuda")

    def lewam_evaluate_handler(a):
        from .lewam_baseline import evaluate

        evaluate(a.task, a.run, a.pairs, evaluation_test(a), a.output, a.batch, a.first, a.seed, a.budget, a.device)

    b = command("lewam-evaluate", "Evaluate with the upstream LeWAM gradient planner", lewam_evaluate_handler)
    b.add_argument("task", choices=("push", "drawer"))
    for name in ("run", "pairs"):
        b.add_argument(name, type=Path)
    add_evaluation_paths(b)
    b.add_argument("--batch", type=int, default=50)
    b.add_argument("--first", type=int)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--budget", type=int, default=50)
    b.add_argument("--device", default="cuda")

    def baseline_evaluate_handler(a):
        from .baselines import evaluate_baseline

        evaluate_baseline(a.task, a.checkpoint, a.scaler, a.pairs, evaluation_test(a), a.output,
                          a.device, a.batch, a.first)

    b = command("baseline-evaluate", "Evaluate a PLDM or DreamerV3 checkpoint with CEM",
                baseline_evaluate_handler, task=True)
    for name in ("checkpoint", "scaler", "pairs"):
        b.add_argument(name, type=Path)
    add_evaluation_paths(b)
    b.add_argument("--device", default="cuda")
    b.add_argument("--batch", type=int)
    b.add_argument("--first", type=int)

    def intact_encode_handler(a):
        from .intact import encode

        encode(a.checkpoint, a.dataset, a.output, a.device)

    b = command("intact-encode", "Encode training frames for an INTACT action head", intact_encode_handler)
    for name in ("checkpoint", "dataset", "output"):
        b.add_argument(name, type=Path)
    b.add_argument("--device", default="cuda")

    def intact_train_handler(a):
        from .intact import train

        train(a.embeddings, a.dataset, a.scaler, a.output, a.seed, a.epochs, a.batch, a.device)

    b = command("intact-train", "Fit a direct action head on frozen LeWM embeddings", intact_train_handler)
    for name in ("embeddings", "dataset", "scaler", "output"):
        b.add_argument(name, type=Path)
    b.add_argument("--seed", type=int, default=3072)
    b.add_argument("--epochs", type=int, default=30)
    b.add_argument("--batch", type=int, default=256)
    b.add_argument("--device", default="cuda")

    def intact_evaluate_handler(a):
        from .intact import evaluate

        evaluate(a.task, a.checkpoint, a.head, a.head_scaler, a.world_scaler, a.pairs, a.test, a.output,
                 a.batch, a.first, a.device)

    b = command("intact-evaluate", "Evaluate direct INTACT planning on fixed pairs", intact_evaluate_handler)
    b.add_argument("task", choices=("push", "drawer"))
    for name in ("checkpoint", "head", "head_scaler", "world_scaler", "pairs", "test", "output"):
        b.add_argument(name, type=Path)
    b.add_argument("--batch", type=int, default=50)
    b.add_argument("--first", type=int)
    b.add_argument("--device", default="cuda")

    def fork_handler(a):
        from .forking import collect_forks

        collect_forks(a.task, a.expert, a.scaler, a.output, a.episodes, a.pairs, a.workers)

    f = command("collect-forks", "Collect paired perturbed transitions from expert start states", fork_handler)
    f.add_argument("task", choices=("push", "drawer"))
    for name in ("expert", "scaler", "output"):
        f.add_argument(name, type=Path)
    f.add_argument("--episodes", type=int, default=2400)
    f.add_argument("--pairs", type=int, default=12000)
    f.add_argument("--workers", type=int, default=1)

    def state_data_handler(a):
        from .state_baseline import state_features

        state_features(a.task, a.dataset, a.output)

    b = command("state-data", "Convert rollout states to the baseline feature vectors", state_data_handler)
    b.add_argument("task", choices=("push", "drawer"))
    b.add_argument("dataset", type=Path)
    b.add_argument("output", type=Path)

    def state_train_handler(a):
        from .state_baseline import state_train

        state_train(a.dataset, a.expert, a.scaler, a.output, a.seed,
                    a.epochs, a.batch, a.device, a.max_updates)

    b = command("state-train", "Train the full simulator-state world model", state_train_handler)
    for name in ("dataset", "expert", "scaler", "output"):
        b.add_argument(name, type=Path)
    b.add_argument("--seed", type=int, default=3072)
    b.add_argument("--epochs", type=int, default=100)
    b.add_argument("--batch", type=int, default=256)
    b.add_argument("--device", default="cuda")
    b.add_argument("--max-updates", type=int, help="Maximum updates per epoch for a short check.")

    def state_evaluate_handler(a):
        from .state_baseline import state_evaluate

        state_evaluate(a.task, a.checkpoint, a.expert, a.scaler, a.proposal, a.pairs,
                       a.test, a.output, a.batch, a.first, a.device)

    b = command("state-evaluate", "Plan with a simulator-state world model", state_evaluate_handler)
    b.add_argument("task", choices=("push", "drawer"))
    for name in ("checkpoint", "expert", "scaler", "proposal", "pairs", "output"):
        b.add_argument(name, type=Path)
    b.add_argument("--test", type=Path, help="Test features generated with state-data.")
    b.add_argument("--batch", type=int, default=50)
    b.add_argument("--first", type=int)
    b.add_argument("--device", default="cuda")

    def dino_evaluate_handler(a):
        from .dino_baseline import dino_evaluate

        dino_evaluate(a.task, a.checkpoint, a.scaler, a.proposal, a.pairs, a.test, a.output,
                      a.batch, a.first, a.seed, a.device, backbone=a.backbone)

    b = command("dino-evaluate", "Plan with the pretrained-encoder patch world model", dino_evaluate_handler)
    b.add_argument("task", choices=("push", "drawer"))
    for name in ("checkpoint", "scaler", "proposal", "pairs", "output"):
        b.add_argument(name, type=Path)
    b.add_argument("--test", type=Path)
    b.add_argument("--backbone", type=Path, help="Local DINOv2 directory if the checkpoint has moved.")
    b.add_argument("--batch", type=int, default=1)
    b.add_argument("--first", type=int, default=100)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--device", default="cuda")

    def optimizer_summary_handler(a):
        from .ablation import optimizer_comparison

        optimizer_comparison(a.results, a.output)

    o = command("summarize-optimizers", "Compute planner comparison points and intervals", optimizer_summary_handler)
    o.add_argument("results", type=Path)
    o.add_argument("output", type=Path)

    def summarize_handler(a):
        from .statistics import summarize

        summarize(a.results, a.output, a.tasks, a.seeds, a.pairs)

    s = command("summarize", "Compute main-table values and paired intervals", summarize_handler)
    s.add_argument("results", type=Path)
    s.add_argument("output", type=Path)
    s.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    s.add_argument("--seeds", nargs="+", type=int, default=TRAINING_SEEDS)
    s.add_argument("--pairs", type=int, default=300)

    def comparison_handler(a):
        from .comparisons import summarize_comparison

        summarize_comparison(a.config, a.results, a.output)

    s = command("summarize-comparison", "Compute configured paired contrasts", comparison_handler)
    for name in ("config", "results", "output"):
        s.add_argument(name, type=Path)

    m = command("compare", "Train and evaluate a configured comparison using prepared datasets",
                compare_command, task=True)
    m.add_argument("--proposal", help="Override the configuration's shared proposal scaler name.")
    m.add_argument("config", type=Path)
    m.add_argument("data", type=Path)
    m.add_argument("output", type=Path)
    m.add_argument("--seed", type=int, default=3072)

    r = command("run", "Collect, train, and evaluate the configured arms in sequence", run_command, task=True)
    r.add_argument("config", type=Path)
    r.add_argument("output", type=Path)
    r.add_argument("--seed", type=int, default=3072)
    r.add_argument("--arm", choices=ARMS, action="append")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--panels", type=Path, help="Use the supplied frozen pair panels.")
    return cli


def main():
    args = parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
