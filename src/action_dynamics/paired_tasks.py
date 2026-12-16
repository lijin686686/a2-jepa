"""Simulation for tabletop pick-place, lateral slide, bin-pick, window, and door-lock."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
import metaworld.policies as P
from metaworld.env_dict import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE as G
from metaworld.policies.policy import move

IMG = 224
CAMS = json.loads(Path(__file__).with_name("cameras.json").read_text())
HAND_LO, HAND_HI = (-0.15, 0.40, 0.15), (0.15, 0.60, 0.25)

PAIRS = {'door-lock': ('door-lock', 'door-unlock', ('site', 'lockStartLock'), 0.02, 3, ('door',)),
 'window': ('window-open', 'window-close', ('site', 'handleOpenStart'), 0.02, 3, ('window',)),
 'plate-slide': ('plate-slide-side',
                 'plate-slide-back-side',
                 ('geom', 'puck'),
                 0.03,
                 3,
                 ('puck_goal',)),
 'pick-place': ('pick-place', 'pick-place', ('body', 'obj'), 0.03, 4, ()),
 'bin-pick': ('bin-picking', 'bin-picking', ('fn', None), 0.03, 4, ())}
POLICY = {'door-lock': 'SawyerDoorLockV3Policy',
 'door-unlock': 'SawyerDoorUnlockV3Policy',
 'window-open': 'SawyerWindowOpenV3Policy',
 'window-close': 'SawyerWindowCloseV3Policy',
 'plate-slide-side': 'SawyerPlateSlideSideV3Policy',
 'plate-slide-back-side': 'SawyerPlateSlideBackSideV3Policy',
 'pick-place': 'SawyerPickPlaceV3Policy',
 'bin-picking': 'SawyerBinPickingV3Policy'}
XY_ONLY = {"plate-slide"}
CARRY = {"bin-pick"}
Z_SAFE = {"bin-pick": 0.20}
DZ = {"bin-pick": 0.03}
FRONT = {"bin-pick": False}
DIRECT = {"bin-pick": False}
CP, CGRIP = 25.0, 0.8
GRIP = dict.fromkeys(PAIRS, 1.0)
SETTLE = dict.fromkeys(PAIRS, 5)
PARTIAL = dict.fromkeys(PAIRS)

AVOID_LO, AVOID_HI = (-0.20, 0.40, 0.15), (0.20, 0.65, 0.25)

from .protocol import EPISODE_LENGTHS


class Carry:
    """Stateful scripted pick-and-place to the env goal (obs[-3:]); one instance per episode.
    Phases: rise to zs -> over grasp point -> descend -> close -> lift -> travel (object over goal) -> lower -> open -> retreat.
    front=True (shelf): approach / leave the grasp point horizontally from -y at the object's height."""
    def __init__(self, zs, dz, front=False, direct=False):
        self.zs, self.dz, self.front, self.ph, self.k, self.direct = zs, dz, front, 0, 0, direct
        self.hist = []

    def _stalled(self, h):                 # no hand progress (> 1 mm) over the last 5 steps
        self.hist.append(np.asarray(h, float).copy())
        return len(self.hist) > 5 and np.linalg.norm(self.hist[-1] - self.hist[-6]) < 0.001

    def get_action(self, obs):
        h, o, tg = obs[:3], obs[4:7], obs[-3:]
        g = o + np.r_[0.0, 0.0, self.dz]
        if self.ph <= 2:                 # safe height frozen once the grasp starts (else a held object raises its own zs)
            self.zs_eff = max(self.zs, g[2] + 0.02) if not self.front else self.zs
        zs = self.zs_eff
        grip, ph = -1.0, self.ph
        if ph == 0:                      # rise (or, front: go to a point in front of the object at its height)
            if self.front:
                to = np.r_[g[0], g[1] - 0.12, g[2]]
                if np.linalg.norm(h - to) < 0.015: self.ph = 2
            else:
                to = np.r_[h[:2], zs]
                if self.direct or h[2] > zs - 0.02 or np.linalg.norm(h[:2] - g[:2]) < 0.02: self.ph = 1
        elif ph == 1:                    # over the grasp point
            to = np.r_[g[:2], zs]
            if np.linalg.norm(h[:2] - g[:2]) < 0.012: self.ph = 2
        elif ph == 2:                    # descend (front: slide in)
            to = g
            if np.linalg.norm(h - g) < 0.012 or self._stalled(h): self.ph, self.k, self.hist = 3, 0, []
        elif ph == 3:                    # close
            to, grip = g, CGRIP; self.k += 1
            if self.k >= 10: self.ph = 5 if self.direct else 4
        elif ph == 4:                    # lift (front: pull out first)
            grip = CGRIP
            to = np.r_[h[0], g[1] - 0.15, g[2] + 0.02] if self.front and h[1] > g[1] - 0.14 else np.r_[h[:2], zs]
            if not (self.front and h[1] > g[1] - 0.14) and h[2] > zs - 0.02: self.ph = 5
        elif ph == 5:                    # travel: put the object over the goal
            grip = CGRIP; off = h - o
            to = np.r_[tg[:2] + off[:2], zs]
            if np.linalg.norm(o[:2] - tg[:2]) < 0.008: self.ph = 6
        elif ph == 6:                    # lower
            grip = CGRIP; off = h - o
            to = np.r_[tg[:2] + off[:2], tg[2] + off[2]]
            if o[2] - tg[2] < 0.008 or self._stalled(h): self.ph, self.k, self.hist = 7, 0, []
        elif ph == 7:                    # open
            to = h.copy(); self.k += 1
            if self.k >= 8: self.ph = 8
        else:                            # retreat up
            to = np.r_[h[:2], max(zs, tg[2] + 0.12)]
        a = np.clip(move(h, to, p=CP), -1, 1)
        return np.r_[a, grip]

def _mk(task):
    e = G[f"{task}-v3-goal-observable"](seed=0)
    e.max_path_length = 10 ** 9
    e._partially_observable = False
    e.model.site_rgba[:, 3] = 0.0
    return e


class Pair:
    def __init__(self, key: str, renderer: bool = True):
        self.key = key
        (ta, tb, self.objdef, self.tol, self.adim, self.fix) = PAIRS[key]
        self.A = _mk(ta)
        self.B = _mk(tb)
        self.ta, self.tb = ta, tb
        self.polA = getattr(P, POLICY[ta])(); self.polB = getattr(P, POLICY[tb])()
        self.cur = self.A; self.dir = "F"
        self.r = mujoco.Renderer(self.A.model, IMG, IMG) if renderer else None
        if renderer:
            self.rB = mujoco.Renderer(self.B.model, IMG, IMG)
        cam = self.cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        c = CAMS[key]
        cam.lookat[:] = c["lookat"]; cam.distance = c["distance"]
        cam.azimuth = c["azimuth"]; cam.elevation = c["elevation"]

    # ---------------- state ----------------
    @property
    def m(self):
        return self.cur.model

    @property
    def d(self):
        return self.cur.data

    def hand(self):
        return self.cur.tcp_center.copy()

    def obj(self):
        k, n = self.objdef
        if k == "fn":
            p = self.cur._get_pos_objects()
        elif k == "site":
            p = self.d.site(n).xpos
        elif k == "body":
            p = self.d.body(n).xpos
        else:
            p = self.d.geom(n).xpos
        p = np.asarray(p, np.float64).copy()
        return p[:2] if self.key in XY_ONLY else p

    def get_state(self):
        d, m = self.d, self.m
        fx = [m.body(b).pos for b in self.fix]
        return np.concatenate([[0.0 if self.dir == "F" else 1.0], d.qpos, d.qvel, d.mocap_pos[0], d.mocap_quat[0], *fx,
                               np.asarray(self.cur._target_pos, np.float64)]).astype(np.float64)

    def set_state(self, s):
        self.dir = "F" if s[0] < 0.5 else "R"
        self.cur = self.A if self.dir == "F" else self.B
        m, d = self.m, self.d
        i = 1
        d.qpos[:] = s[i:i + m.nq]; i += m.nq
        d.qvel[:] = s[i:i + m.nv]; i += m.nv
        d.mocap_pos[0] = s[i:i + 3]; i += 3
        d.mocap_quat[0] = s[i:i + 4]; i += 4
        for b in self.fix:
            m.body(b).pos[:] = s[i:i + 3]; i += 3
        self.cur._target_pos = s[i:i + 3].copy()
        mujoco.mj_forward(m, d)
        self.cur.curr_path_length = 0
        self.cur._prev_obs = self.cur._get_curr_obs_combined_no_goal()

    def obs(self):
        return self.cur._get_obs()

    def render(self):
        r = self.r if self.cur is self.A else self.rB
        r.update_scene(self.d, camera=self.cam)
        return r.render().copy()

    def step(self, a):
        a = np.asarray(a, np.float64)
        full = np.concatenate([a, [GRIP[self.key]]]) if self.adim == 3 else a
        _, _, _, _, info = self.cur.step(full.astype(np.float32))
        self.last_info = info
        return info

    def success(self):
        return bool(getattr(self, "last_info", {}).get("success", 0.0) > 0.5)

    # ---------------- resets ----------------
    def _hand_to(self, env, p, steps=100):
        env.hand_init_pos = np.asarray(p, np.float64)
        env._reset_hand(steps=steps)
        env.curr_path_length = 0

    def _reset_env(self, env, vec):
        mujoco.mj_resetData(env.model, env.data)
        env.hand_init_pos = np.array([0, 0.6, 0.2], np.float64)
        env._freeze_rand_vec = True; env._last_rand_vec = np.asarray(vec, np.float64)
        env.reset()

    def _draw_A(self, rng):
        lo, hi = self.A._random_reset_space.low, self.A._random_reset_space.high
        for _ in range(1000):
            v = rng.uniform(lo, hi)
            if self.key == "pick-place":
                if np.linalg.norm(v[:2] - v[3:5]) < 0.15 or v[4] > 0.84:
                    continue
                v = v.copy(); v[5] = v[2]
            return v
        raise RuntimeError("rand vec")

    def _wrap(self, env, pol):
        adim = self.adim
        return lambda obs: np.clip(pol.get_action(env._get_obs()), -1, 1)[:adim]

    def reset(self, dir_: str, rng: np.random.Generator):
        meta = {}
        A = self.A
        self.cur, self.dir = A, "F"
        for attempt in range(20):
            vA = self._draw_A(rng)
            self._reset_env(A, vA)
            h0 = rng.uniform(HAND_LO, HAND_HI)
            self._hand_to(A, h0)
            A._prev_obs = A._get_curr_obs_combined_no_goal()
            meta.update(randA=vA.tolist(), hand0=h0.tolist(), objA0=self.obj().tolist())
            if dir_ == "F":
                meta["attempts"] = 1
                return self._wrap(A, self.polA), meta
            ok = False
            o0 = self.obj().copy()
            for t in range(300):
                self.step(np.clip(self.polA.get_action(A._get_obs()), -1, 1)[:self.adim])
                if (self.success() if PARTIAL[self.key] is None else np.linalg.norm(self.obj() - o0) >= PARTIAL[self.key]):
                    ok = True
                    break
            if ok:
                for t in range(SETTLE[self.key]):
                    self.step(np.clip(self.polA.get_action(A._get_obs()), -1, 1)[:self.adim])
                break
        meta["attempts"] = attempt + 1
        meta["fwd_ok"] = bool(ok)
        objA_end = self.obj().copy(); meta["objA_end"] = objA_end.tolist()
        # release, lift, move to a new hand start (same distribution)

        for t in range(10):
            A.step(np.r_[0.0, 0.0, 0.0, -1.0].astype(np.float32))
        up = self.hand() + np.r_[0.0, 0.0, 0.12]
        for t in range(40):
            A.step(np.r_[np.clip(move(self.hand(), up, p=10.0), -1, 1), -1.0].astype(np.float32))
            if np.linalg.norm(self.hand() - up) < 0.01:
                break
        h1 = rng.uniform(HAND_LO, HAND_HI)
        for t in range(100):
            A.step(np.r_[np.clip(move(self.hand(), h1, p=10.0), -1, 1), -1.0].astype(np.float32))
            if np.linalg.norm(self.hand() - h1) < 0.005:
                break
        meta["move_steps"] = t + 1
        meta["hand0"] = h1.tolist()
        meta["obj_drift_on_move"] = float(np.linalg.norm(self.obj() - objA_end))
        obj_pre = self.obj().copy()
        st = (A.data.qpos.copy(), A.data.qvel.copy(), A.data.mocap_pos.copy(), A.data.mocap_quat.copy())
        B = self.B
        self._reset_env(B, self._vec_B(vA))
        for b in self.fix:
            B.model.body(b).pos[:] = A.model.body(b).pos
        self._target_B(vA, meta)
        B.data.qpos[:], B.data.qvel[:], B.data.mocap_pos[:], B.data.mocap_quat[:] = st
        mujoco.mj_forward(B.model, B.data)
        B.curr_path_length = 0
        B._prev_obs = B._get_curr_obs_combined_no_goal()
        self.cur, self.dir = B, "R"
        meta["transplant_obj_err"] = float(np.linalg.norm(self.obj() - obj_pre))
        if self.key in CARRY:
            try:
                B.obj_init_pos = np.asarray(B._get_pos_objects(), np.float64).copy()
            except Exception:
                pass
            meta["targetB"] = np.asarray(B._target_pos).tolist(); self.last_info = {}
            pol = Carry(Z_SAFE[self.key], DZ[self.key], front=FRONT[self.key], direct=DIRECT[self.key])
            return (lambda obs, pol=pol: np.clip(pol.get_action(B._get_obs()), -1, 1)), meta
        if self.key == "pick-place":
            B.obj_init_pos = np.asarray(B._get_pos_objects(), np.float64).copy()
            B.maxPlacingDist = float(np.linalg.norm(np.r_[B.obj_init_pos[:2], B.heightTarget] - B._target_pos) + B.heightTarget)
            B.maxPushDist = float(np.linalg.norm(B.obj_init_pos[:2] - B._target_pos[:2]))
        meta["targetB"] = np.asarray(B._target_pos).tolist()
        self.last_info = {}
        return self._wrap(B, self.polB), meta

    def _vec_B(self, vA):
        if self.key in ("door-lock", "window"):
            return vA[:3]
        if self.key == "bin-pick":
            return np.asarray(vA, np.float64).copy()
        if self.key == "pick-place":
            return np.r_[vA[3:6], vA[0:3]]
        return np.r_[vA[3:6], vA[0], vA[1], 0.015]

    def _target_B(self, vA, meta):
        if self.key == "bin-pick":
            self.B._target_pos = np.asarray(meta["objA0"], np.float64).copy()


class PairedTask(Pair):
    def __init__(self, task, renderer=True):
        super().__init__(task, renderer)
        self.task = task

    def render(self, via=None):
        if via is None:
            return super().render()
        tgt = via.A if self.dir == "F" else via.B
        for b in self.fix:
            tgt.model.body(b).pos[:] = self.m.body(b).pos
        r = via.r if tgt is via.A else via.rB
        r.update_scene(self.d, camera=via.cam)
        return r.render().copy()

    def reset(self, kind, rng):
        if kind == "base":
            return super().reset("F", rng)
        if kind == "object-reverse":
            return super().reset("R", rng)
        if kind == "effector-only":
            _, meta = super().reset("F", rng)
            h = self.hand()
            for _ in range(100):
                t = rng.uniform(AVOID_LO, AVOID_HI)
                if np.linalg.norm(t - h) >= 0.10:
                    break
            meta["target"] = t.tolist()
            adim = self.adim

            def pol(obs, t=t):
                a = np.clip(move(self.hand(), t, p=10.0), -1, 1)
                return np.r_[a, -1.0] if adim == 4 else a
            return pol, meta
        raise ValueError(kind)


def run_episode(env, kind, rng, sigma=None, render=True, L=None):
    """Same row convention as mwenv.run_episode: row t = frame before action t, executed action t, state before it."""
    L = L or EPISODE_LENGTHS[env.task]
    pol, meta = env.reset(kind, rng)
    obj_start = env.obj()
    F, A, S, H, O, X = [], [], [], [], [], []
    ok_first = -1
    for t in range(L):
        if render:
            F.append(env.render())
        S.append(env.get_state()); H.append(env.hand()); O.append(env.obj())
        a = np.asarray(pol(env.obs()), np.float64)
        X.append(a.astype(np.float32).copy())
        if sigma is not None:
            a = np.clip(a + np.asarray(sigma) * rng.standard_normal(a.shape), -1, 1)
        A.append(a.astype(np.float32))
        env.step(a)
        if ok_first < 0 and kind in ("base", "object-reverse") and env.success():
            ok_first = t + 1
    out = dict(action=np.stack(A), expert_action=np.stack(X), state=np.stack(S), hand=np.stack(H).astype(np.float32),
               obj=np.stack(O).astype(np.float32), meta=meta)
    if render:
        out["pixels"] = np.stack(F)
    meta["obj_moved"] = float(np.linalg.norm(out["obj"] - obj_start, axis=-1).max())
    meta["mw_success_first"] = int(ok_first)
    meta["end_hand"] = out["hand"][-1].tolist(); meta["end_obj"] = out["obj"][-1].tolist()
    return out
