"""Alternative MPC optimizers with common physical action scaling."""

import time

import numpy as np
import torch


def colored_noise(beta, shape, T, gen, device):
    """shape (..., T, d) noise with power spectrum 1/f^beta along T (unit variance per sequence)."""
    n = shape[:-2]; d = shape[-1]
    f = torch.fft.rfftfreq(T, device=device); f[0] = f[1] if T > 1 else 1.0
    amp = f ** (-beta / 2.0)
    re = torch.randn(*n, d, len(f), generator=gen, device=device); im = torch.randn(*n, d, len(f), generator=gen, device=device)
    x = torch.fft.irfft((re + 1j * im) * amp, n=T)
    x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-8)
    return x.transpose(-1, -2)


class Planner:
    """Solver with the swm interface used by WorldModelPolicy (only __call__/solve and the protocol attributes)."""

    def __init__(self, base, mu_m, s_m, mu_p, s_p, kind, samples, adim, log, restarts=1):
        self.b, self.kind, self.N, self.adim, self.log, self.K = base, kind, samples, adim, log, restarts
        t = lambda v: torch.as_tensor(np.tile(np.asarray(v, np.float64), 5), dtype=torch.float32, device=base.device)
        self.m0 = (t(mu_p) - t(mu_m)) / t(s_m); self.v0 = t(s_p) / t(s_m)
        self.lo, self.hi = (-1 - t(mu_m)) / t(s_m), (1 - t(mu_m)) / t(s_m)

    def configure(self, **kw):
        self.b.configure(**kw)

    def __getattr__(self, k):
        return getattr(self.__dict__["b"], k)

    def __call__(self, info_dict, init_action=None):
        return self.solve(info_dict, init_action)

    def _expand(self, info, n, S):
        b = self.b; out = {}
        for k, v in info.items():
            if torch.is_tensor(v):
                td = b.dtype if v.is_floating_point() else None
                out[k] = v.to(device=b.device, dtype=td).unsqueeze(1).expand(n, S, *v.shape[1:])
            elif isinstance(v, np.ndarray):
                out[k] = np.repeat(v[:, None, ...], S, axis=1)
            else:
                out[k] = v
        return out

    def cost(self, info, cand):
        return self.b.model.get_cost(self._expand(info, cand.shape[0], cand.shape[1]), cand)

    def solve(self, info, init_action=None):
        b = self.b; n = len(next(iter(info.values()))); H, D = b.horizon, b.action_dim
        t0 = time.time(); clip = lambda x: torch.maximum(torch.minimum(x, self.hi), self.lo)
        nev = 0
        def gbp(x0, steps):
            x = x0.clone().requires_grad_(True); opt = torch.optim.Adam([x], lr=0.2)
            with torch.enable_grad():
                for _ in range(steps):
                    opt.zero_grad(); c = self.cost(info, x).sum(); c.backward(); opt.step()
                    with torch.no_grad():
                        x.copy_(clip(x))
            with torch.inference_mode():
                c = self.cost(info, x.detach())
            return x.detach()[torch.arange(n, device=b.device), c.argmin(1)], steps * 3 * x.shape[1] + x.shape[1]
        if self.kind == "gbp":
            x0 = clip(torch.randn(n, self.K, H, D, generator=b.torch_gen, device=b.device) * self.v0 + self.m0)
            plan, nev = gbp(x0, 100)
        elif self.kind == "mppi":
            with torch.inference_mode():
                mean = self.m0.expand(n, H, -1).clone(); std = self.v0.expand(n, H, -1).clone()
                for it in range(b.n_steps):
                    cand = clip(torch.randn(n, self.N, H, D, generator=b.torch_gen, device=b.device) * std.unsqueeze(1) + mean.unsqueeze(1))
                    cand[:, 0] = clip(mean); costs = self.cost(info, cand).float(); nev += self.N
                    lam = costs.std(1, keepdim=True) + 1e-6; w = torch.softmax(-(costs - costs.min(1, keepdim=True).values) / lam, 1)
                    mean = (w[..., None, None] * cand).sum(1)
            plan = mean
        else:
            iters = 20 if self.kind == "hybrid" else b.n_steps
            with torch.inference_mode():
                mean = self.m0.expand(n, H, -1).clone(); std = self.v0.expand(n, H, -1).clone(); elites = None
                best_c = torch.full((n,), float("inf"), device=b.device); best_x = mean.clone()
                for it in range(iters):
                    if self.kind in ("cem", "hybrid"):
                        S = self.N; eps = torch.randn(n, S, H, D, generator=b.torch_gen, device=b.device)
                    else:
                        S = max(int(self.N * 1.25 ** (-it)), 2 * b.topk)
                        eps = colored_noise(2.0, (n, S, H * 5, self.adim), H * 5, b.torch_gen, b.device).reshape(n, S, H, D)
                    cand = eps * std.unsqueeze(1) + mean.unsqueeze(1)
                    if self.kind == "icem" and elites is not None:
                        cand = torch.cat([cand, elites[:, : max(1, int(0.3 * b.topk))]], 1)
                    if self.kind == "icem" and it == iters - 1:
                        cand = torch.cat([cand, mean.unsqueeze(1)], 1)
                    if self.kind in ("cem", "hybrid"):
                        cand[:, 0] = mean
                    cand = clip(cand)
                    costs = self.cost(info, cand); nev += cand.shape[1]
                    ti = torch.topk(costs, k=b.topk, dim=1, largest=False).indices
                    top = cand[torch.arange(n, device=b.device)[:, None], ti]; elites = top
                    cb = costs.gather(1, ti[:, :1])[:, 0]; better = cb < best_c
                    best_c = torch.where(better, cb, best_c); best_x[better] = top[better, 0]
                    if self.kind == "icem":
                        mean = 0.1 * mean + 0.9 * top.mean(1); std = 0.1 * std + 0.9 * top.std(1)
                    else:
                        mean, std = top.mean(1), top.std(1)
            plan = best_x if self.kind == "icem" else mean   # 11-24 audit: official iCEM executes the best-scored sequence
            if self.kind == "hybrid":
                plan, ng = gbp(torch.cat([mean.unsqueeze(1), elites], 1), 50); nev += ng
        with torch.inference_mode():
            lm = self.cost(info, clip(plan)[:, None])[:, 0].float().cpu().numpy()
        nev += 1 if self.kind not in ("gbp", "hybrid") else 0
        self.log.append(dict(L_model=lm, sec=time.time() - t0, nev=nev))
        return {"actions": clip(plan).detach().cpu()}
