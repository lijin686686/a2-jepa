"""Terminal latent criterion and shared-proposal CEM."""

import numpy as np
import torch
import torch.nn.functional as F


def terminal_cost(info_dict):
    pred_emb = info_dict["predicted_emb"]
    goal_emb = info_dict["goal_emb"]
    if goal_emb.ndim == pred_emb.ndim - 1:
        goal_emb = goal_emb.unsqueeze(1)
    goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)
    return F.mse_loss(pred_emb[..., -1:, :], goal_emb[..., -1:, :].detach(),
                      reduction="none").sum(dim=tuple(range(2, pred_emb.ndim)))


def batch_safe_criterion(model):
    import types

    def criterion(self, info_dict):
        return terminal_cost(info_dict)

    model.criterion = types.MethodType(criterion, model)


class PhysCEM:
    """CEM with a shared physical proposal mapped through each model scaler."""

    def __init__(self, base, mu_m, s_m, mu_p, s_p, clip):
        self.b = base
        t = lambda v: torch.as_tensor(np.tile(np.asarray(v, np.float64), 5), dtype=torch.float32, device=base.device)
        self.m0 = (t(mu_p) - t(mu_m)) / t(s_m)
        self.v0 = t(s_p) / t(s_m)
        self.lo, self.hi = (-1 - t(mu_m)) / t(s_m), (1 - t(mu_m)) / t(s_m)
        self.clip = clip

    def configure(self, **kw):
        self.b.configure(**kw)

    def __getattr__(self, k):
        return getattr(self.__dict__["b"], k)

    def __call__(self, info_dict, init_action=None):
        return self.solve(info_dict, init_action)

    @torch.inference_mode()
    def solve(self, info_dict, init_action=None):
        b = self.b
        assert init_action is None
        n = len(next(iter(info_dict.values())))
        mean = self.m0.expand(n, b.horizon, -1).clone().to(b.dtype)
        var = self.v0.expand(n, b.horizon, -1).clone().to(b.dtype)
        expanded = {}
        for k, v in info_dict.items():
            if torch.is_tensor(v):
                td = b.dtype if v.is_floating_point() else None
                expanded[k] = v.to(device=b.device, dtype=td).unsqueeze(1).expand(n, b.num_samples, *v.shape[1:])
            elif isinstance(v, np.ndarray):
                expanded[k] = np.repeat(v[:, None, ...], b.num_samples, axis=1)
            else:
                expanded[k] = v
        for step in range(b.n_steps):
            cand = torch.randn(n, b.num_samples, b.horizon, b.action_dim, generator=b.torch_gen, device=b.device, dtype=b.dtype)
            cand = cand * var.unsqueeze(1) + mean.unsqueeze(1)
            cand[:, 0] = mean
            if self.clip:
                cand = torch.maximum(torch.minimum(cand, self.hi), self.lo)
            costs = b.model.get_cost(expanded, cand)
            _, topk_inds = torch.topk(costs, k=b.topk, dim=1, largest=False)
            bi = torch.arange(n, device=b.device).unsqueeze(1).expand(-1, b.topk)
            top = cand[bi, topk_inds]
            mean = top.mean(dim=1)
            var = top.std(dim=1)
        return {"actions": mean.detach().cpu()}
