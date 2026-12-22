import random
import unittest

import numpy as np
import torch

from action_dynamics.cem import PhysCEM, terminal_cost
from action_dynamics.budget import FixedStepSampler
from action_dynamics.comparisons import choices_draw_order, joint_draw_order, pooled_shift_draw_order
from action_dynamics.collect import shuffled_actions
from action_dynamics.idm import inverse_loss, make_head
from action_dynamics.pairs import goal_images, select_pairs, success
from action_dynamics.scaler import fit
from action_dynamics.statistics import paired_bootstrap, summarize


class ProtocolTests(unittest.TestCase):
    def test_population_scaler(self):
        result = fit(np.asarray([[0, 2], [2, 6]], np.float32))
        self.assertEqual(result, {"mean": [1.0, 4.0], "scale": [1.0, 2.0], "std": [1.0, 2.0], "n": 2})

    def test_frozen_pairs(self):
        hands = np.stack([np.arange(100) / 100, np.zeros(100), np.zeros(100)], axis=1)
        objects = np.zeros((100, 2))
        lengths = np.asarray([50, 50])
        before = select_pairs("push", hands, objects, hands, lengths, 2)
        after = select_pairs("push", hands, objects, hands, lengths, 2)
        self.assertEqual(before["t"].tolist(), [22, 2])
        for key, value in before.items():
            np.testing.assert_array_equal(value, after[key])
        np.testing.assert_array_equal(before["grow"] - before["row"], 25)
        self.assertFalse(success("push", hands[0], objects[0], hands[25], objects[25]))

    def test_goal_render_rejects_missing_or_incorrect_state(self):
        class Simulator:
            def set_state(self, state):
                self.state = state

            def hand(self):
                return self.state[:3]

            def obj(self):
                return self.state[3:]

            def render(self):
                return np.full((2, 2, 3), self.state[-1], dtype=np.uint8)

        state = np.arange(1, 6, dtype=np.float64)[None]
        panel = {"grow": [1], "goal_state": state,
                 "goal_hand": state[:, :3], "goal_obj": state[:, 3:]}
        archive = {"pixels": np.zeros((2, 2, 2, 3), np.uint8)}
        np.testing.assert_array_equal(goal_images(panel, archive, Simulator()), archive["pixels"][1:])
        images = goal_images(panel, None, Simulator())
        np.testing.assert_array_equal(images, np.full((1, 2, 2, 3), 5, np.uint8))
        with self.assertRaisesRegex(ValueError, "invalid simulator goal state"):
            goal_images(dict(panel, goal_state=np.zeros_like(state)), None, Simulator())
        with self.assertRaisesRegex(ValueError, "hand or object target"):
            goal_images(dict(panel, goal_obj=np.zeros((1, 2))), None, Simulator())

    def test_paired_bootstrap_draw_order(self):
        values = np.arange(2 * 3 * 4 * 2, dtype=np.float64).reshape(2, 3, 4, 2)
        points, boot = paired_bootstrap(values, draws=5)
        reference_rng = np.random.default_rng(0)
        selected = reference_rng.integers(2, size=(5, 2, 1))
        for i in range(3):
            pairs = reference_rng.integers(4, size=(5, 2, 4))
            np.testing.assert_array_equal(boot[i], 100 * values[selected, i, pairs].mean(axis=(1, 2)))
        np.testing.assert_array_equal(boot[3], boot[1:3].mean(axis=0))
        np.testing.assert_array_equal(points[3], points[1:3].mean(axis=0))

    def test_summarize_resamples_tasks_independently(self):
        import json
        import tempfile
        from pathlib import Path
        rng = np.random.default_rng(1)
        outcomes = rng.random((2, 3, 4, 6)) < 0.5
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for task in ("push", "drawer"):
                for i, seed in enumerate((3072, 3073)):
                    for j, split in enumerate(("base", "effector-only", "object-reverse")):
                        for k, arm in enumerate(("expert", "expert-idm", "excitation", "excitation-idm")):
                            path = folder / task / str(seed) / arm / f"{split}.jsonl"
                            path.parent.mkdir(parents=True, exist_ok=True)
                            path.write_text("".join(json.dumps(dict(k=n, ep=n, t=0, success=bool(outcomes[i, j, k, n]))) + "\n"
                                                    for n in range(6)))
            rows = summarize(folder, folder / "summary.csv", tasks=("push", "drawer"), seeds=(3072, 3073), count=6)
        bounds = {task: [(row["low"], row["high"]) for row in rows if row["task"] == task] for task in ("push", "drawer")}
        # Identical data in both tasks: shared resampling indices would give identical intervals.
        self.assertNotEqual(bounds["push"], bounds["drawer"])

    def test_shuffled_replay_preserves_blocks(self):
        actions = np.arange(200 * 4).reshape(200, 4)
        shuffled = shuffled_actions(actions, "push", 2, 100)
        before = set(map(tuple, actions.reshape(-1, 20)))
        after = set(map(tuple, shuffled.reshape(-1, 20)))
        self.assertEqual(before, after)

    def test_fixed_update_sampler_discards_partial_batches(self):
        seed = 79
        sampler = FixedStepSampler(13, 4, 6, torch.Generator().manual_seed(seed))
        reference = torch.Generator().manual_seed(seed)
        expected = [index for _ in range(2) for index in torch.randperm(13, generator=reference)[:12].tolist()]
        self.assertEqual(len(sampler), 24)
        self.assertEqual(list(sampler), expected)

    def test_joint_bootstrap_pairs_every_arm(self):
        base = np.arange(2 * 3 * 4).reshape(2, 3, 4)
        values = np.stack([base, base + 1], axis=-1)
        points, draws = joint_draw_order(values, np.random.default_rng(0))
        np.testing.assert_allclose(points[..., 1] - points[..., 0], 100, rtol=0, atol=1e-10)
        np.testing.assert_allclose(draws[..., 1] - draws[..., 0], 100, rtol=0, atol=1e-10)

    def test_pooled_bootstrap_supports_a_smaller_base_panel(self):
        base = np.zeros((2, 2, 1), dtype=np.int8)
        shifted = np.ones((2, 4, 1), dtype=np.int8)
        points, draws = pooled_shift_draw_order((base, shifted, shifted), seed=0, interleaved=True)
        np.testing.assert_array_equal(points[:, 0], [0, 100, 100, 100])
        np.testing.assert_array_equal(draws[..., 0], np.broadcast_to(points, (4, 2000)))

    def test_choices_bootstrap_restarts_each_readout(self):
        base = np.arange(8, dtype=np.int8).reshape(2, 4, 1)
        _, draws = choices_draw_order((base, base + 1, base + 2), seed=15)
        rng = random.Random(15)
        for trial in range(3):
            seeds = rng.choices(range(2), k=2)
            expected = sum(
                int(panel[seed, rng.choices(range(4), k=4), 0].sum())
                for seed in seeds for panel in (base + 1, base + 2)
            )
            self.assertEqual(draws[3, trial, 0], 100 * expected / 16)


class ModelTests(unittest.TestCase):
    def test_inverse_head_and_loss(self):
        torch.manual_seed(17)
        head = make_head(8, 5)
        embeddings = torch.randn(2, 4, 8)
        actions = torch.randn(2, 4, 5)
        pair = torch.cat([embeddings[:, :-1], embeddings[:, 1:]], dim=-1)
        output = head(pair)
        self.assertEqual(output.shape, (2, 3, 5))
        torch.testing.assert_close(inverse_loss(head, embeddings, actions),
                                   (output - actions[:, :-1]).pow(2).mean(), atol=0, rtol=0)

    def test_three_block_inverse_head_keeps_executor_order(self):
        torch.manual_seed(17)
        head = make_head(8, 5, 3)
        embeddings = torch.randn(2, 4, 8)
        actions = torch.randn(2, 4, 5)
        endpoints = torch.cat([embeddings[:, :1], embeddings[:, 3:]], dim=-1)
        target = actions[:, :3].reshape(2, 1, 15)
        self.assertEqual(head(endpoints).shape, target.shape)
        torch.testing.assert_close(inverse_loss(head, embeddings, actions, 3),
                                   (head(endpoints) - target).pow(2).mean(), atol=0, rtol=0)

    def test_terminal_cost_broadcasts_goals(self):
        predictions = torch.tensor([[[[20., 20.], [1., 2.]], [[10., 10.], [4., 5.]]],
                                    [[[2., 2.], [3., 2.]], [[0., 0.], [2., 3.]]]])
        goals = torch.tensor([[[1., 1.]], [[3., 3.]]], requires_grad=True)
        cost = terminal_cost({"predicted_emb": predictions, "goal_emb": goals})
        torch.testing.assert_close(cost, torch.tensor([[1., 25.], [1., 1.]]))

    def test_physical_proposal_uses_model_coordinates(self):
        class Base:
            device = "cpu"

        cem = PhysCEM(Base(), [0.2], [0.5], [0.1], [0.4], clip=True)
        torch.testing.assert_close(cem.m0, torch.full((5,), -0.2))
        torch.testing.assert_close(cem.v0, torch.full((5,), 0.8))
        torch.testing.assert_close(cem.lo, torch.full((5,), -2.4))
        torch.testing.assert_close(cem.hi, torch.full((5,), 1.6))


if __name__ == "__main__":
    unittest.main()
