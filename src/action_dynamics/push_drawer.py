"""Push and Drawer simulation and expert rollouts."""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
import metaworld.policies as P
from metaworld.env_dict import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE as G
from metaworld.policies.policy import move

EP_LEN = 100
IMG = 224
TASKS = {"drawer": "drawer-open-v3", "push": "push-v3"}
ADIM = {"drawer": 3, "push": 4}          # drawer: gripper fixed open (-1), not part of the action
CAM = dict(lookat=(0.0, 0.63, 0.05), distance=0.95, azimuth=270.0, elevation=-62.0)


class MW:
    def __init__(self, task: str, renderer: bool = True):
        self.task = task
        self.env = G[f"{TASKS[task]}-goal-observable"](seed=0)
        self.env.max_path_length = 10 ** 9
        self.env._partially_observable = False
        m = self.m = self.env.model
        self.d = self.env.data
        m.site_rgba[:, 3] = 0.0
        if task == "push":
            m.geom("objGeom").rgba[:] = (0.1, 0.3, 0.95, 1.0)
        self.r = mujoco.Renderer(m, IMG, IMG) if renderer else None
        cam = self.cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = CAM["lookat"]; cam.distance = CAM["distance"]
        cam.azimuth = CAM["azimuth"]; cam.elevation = CAM["elevation"]
        self.pol = {"open": P.SawyerDrawerOpenV3Policy(), "close": P.SawyerDrawerCloseV3Policy(),
                    "push": P.SawyerPushV3Policy()}

    # ---------------- state ----------------
    def hand(self):
        return self.env._get_obs()[:3].copy()

    def obj(self):
        """drawer: handle y (opening coordinate); push: puck xy."""
        o = self.env._get_obs()
        return o[5:6].copy() if self.task == "drawer" else o[4:6].copy()

    def extra(self):
        return (self.m.body("drawer").pos.copy() if self.task == "drawer" else np.asarray(self.env._target_pos, np.float64).copy())

    def get_state(self):
        d = self.d
        return np.concatenate([d.qpos, d.qvel, d.mocap_pos[0], d.mocap_quat[0], self.extra()]).astype(np.float64)

    def set_state(self, s):
        m, d = self.m, self.d
        nq, nv = m.nq, m.nv
        i = 0
        d.qpos[:] = s[i:i + nq]; i += nq
        d.qvel[:] = s[i:i + nv]; i += nv
        d.mocap_pos[0] = s[i:i + 3]; i += 3
        d.mocap_quat[0] = s[i:i + 4]; i += 4
        if self.task == "drawer":
            m.body("drawer").pos[:] = s[i:i + 3]
        else:
            self.env._target_pos = s[i:i + 3].copy()
        mujoco.mj_forward(m, d)
        self.env.curr_path_length = 0

    def obs(self):
        return self.env._get_obs()

    def render(self, via=None):
        """via: another MW of the same task whose renderer is borrowed (its model gets this env's drawer pose)."""
        if via is None:
            self.r.update_scene(self.d, camera=self.cam)
            return self.r.render().copy()
        if self.task == "drawer":
            via.m.body("drawer").pos[:] = self.m.body("drawer").pos
        via.r.update_scene(self.d, camera=via.cam)
        return via.r.render().copy()

    def step(self, a):
        """a: ADIM-d executed action (already clipped)."""
        a = np.asarray(a, np.float64)
        full = np.concatenate([a, [-1.0]]) if self.task == "drawer" else a
        self.env.step(full.astype(np.float32))

    # ---------------- resets ----------------
    def _base_reset(self):
        """Canonical, history-free reset: clear all sim data (incl. warm start), default hand start, env.reset()."""
        mujoco.mj_resetData(self.m, self.d)
        self.env.hand_init_pos = np.array([0, 0.6, 0.2], np.float64)
        self.env.reset()

    def _hand_to(self, p):
        self.env.hand_init_pos = np.asarray(p, np.float64)
        self.env._reset_hand(steps=100)
        self.env.curr_path_length = 0

    def reset(self, kind: str, rng: np.random.Generator):
        """Sets a random start for this kind; returns the kind's scripted policy fn(obs)->clipped action, and meta."""
        self._base_reset()
        meta = {}
        if self.task == "drawer":
            x = rng.uniform(-0.1, 0.1)
            self.m.body("drawer").pos[:] = (x, 0.9, 0.0)
            j = self.m.joint("goal_slidey").qposadr[0]
            u = rng.uniform(0.06, 0.16) if kind == "object-reverse" else 0.0
            self.d.qpos[j] = -u
            self.d.qvel[:] = 0
            mujoco.mj_forward(self.m, self.d)
            hy_hi = (0.65 - u) if kind == "object-reverse" else 0.65
            hand0 = (rng.uniform(-0.15, 0.15), rng.uniform(0.45, hy_hi), rng.uniform(0.15, 0.25))
            self._hand_to(hand0)
            meta.update(drawer_x=x, open0=u)
            if kind == "base":
                pol = self.pol["open"]
            elif kind == "object-reverse":
                pol = self.pol["close"]
            elif kind == "effector-only":
                tgt = self._avoid_target(rng, lo=(-0.2, 0.45, 0.15), hi=(0.2, 0.66, 0.25))
                meta["target"] = tgt.tolist()
                pol = _Reach(tgt)
            else:
                raise ValueError(kind)
        else:
            if kind == "object-reverse":
                py = rng.uniform(0.74, 0.82)
                puck = np.array([rng.uniform(-0.1, 0.1), py, 0.02])
                goal = np.array([rng.uniform(-0.1, 0.1), py - rng.uniform(0.12, 0.16), 0.02])
            elif kind == "effector-only":
                puck = np.array([rng.uniform(-0.1, 0.1), rng.uniform(0.6, 0.9), 0.02])
                goal = np.array([rng.uniform(-0.1, 0.1), rng.uniform(0.8, 0.9), 0.02])
            else:
                puck = np.array([rng.uniform(-0.1, 0.1), rng.uniform(0.6, 0.7), 0.02])
                goal = np.array([rng.uniform(-0.1, 0.1), rng.uniform(0.8, 0.9), 0.02])
            self.env.obj_init_pos = puck
            self.env._set_obj_xyz(puck)
            self.env._target_pos = goal
            hand0 = (rng.uniform(-0.15, 0.15), rng.uniform(0.45, 0.60), rng.uniform(0.12, 0.25))
            self._hand_to(hand0)
            meta.update(puck0=puck.tolist(), goal=goal.tolist())
            if kind in ("base", "object-reverse"):
                pol = self.pol["push"]
            elif kind == "effector-only":
                tgt = self._avoid_target(rng, lo=(-0.2, 0.45, 0.12), hi=(0.2, 0.85, 0.25))
                meta["target"] = tgt.tolist()
                pol = _Reach(tgt, grip=0.0)
            else:
                raise ValueError(kind)
        meta["hand0"] = list(map(float, hand0))
        adim = ADIM[self.task]
        return (lambda obs: np.clip(pol.get_action(obs), -1, 1)[:adim]), meta

    def _avoid_target(self, rng, lo, hi):
        h = self.hand()
        for _ in range(100):
            t = rng.uniform(lo, hi)
            if np.linalg.norm(t - h) >= 0.10:
                return t
        return t


class _Reach:
    def __init__(self, tgt, grip=-1.0):
        self.tgt, self.grip = np.asarray(tgt), grip

    def get_action(self, obs):
        return np.concatenate([move(obs[:3], self.tgt, p=10.0), [self.grip]])



def run_episode(env: MW, kind: str, rng: np.random.Generator, sigma=None, render=True):
    """Record each row before executing its action."""
    pol, meta = env.reset(kind, rng)
    obj_start = env.obj()
    F, A, S, H, O, X = [], [], [], [], [], []
    for t in range(EP_LEN):
        if render:
            F.append(env.render())
        S.append(env.get_state()); H.append(env.hand()); O.append(env.obj())
        a = pol(env.obs())
        X.append(np.asarray(a, np.float32).copy())
        if sigma is not None:
            eta = rng.standard_normal(a.shape)
            a = np.clip(a + 1.0 * np.asarray(sigma) * eta, -1, 1)
        A.append(a.astype(np.float32))
        env.step(a)
    out = dict(action=np.stack(A), expert_action=np.stack(X), state=np.stack(S), hand=np.stack(H).astype(np.float32),
               obj=np.stack(O).astype(np.float32), meta=meta)
    if render:
        out["pixels"] = np.stack(F)
    meta["obj_moved"] = float(np.abs(out["obj"] - obj_start).max())
    meta["end_hand"] = out["hand"][-1].tolist(); meta["end_obj"] = out["obj"][-1].tolist()
    return out
