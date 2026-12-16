"""Model interfaces for the external PLDM and DreamerV3 baselines."""

import torch
from torch import nn
import torch.nn.functional as F

RES = 64
BLOCK = 5


class PLDM(nn.Module):
    """JEPA (pldm/models/jepa.py) with rnnV2 predictor: GRU(input=action, hidden=512), output through the backbone's
    final LayerNorm (tie_backbone_ln); IDM = MLP '512' on [z_t, z_t+1] -> action block (objectives/idm.py)."""

    HP = dict(sim_coeff=1.0, std_coeff=3.9843, cov_coeff=6.9238, std_coeff_t=0.24535, cov_coeff_t=0.0,
              sim_coeff_t=0.74242, idm_coeff=1.072, base_lr=0.0007, batch=64, n_steps=16)

    def __init__(self, adim):
        super().__init__()
        from pldm.models.encoders.impala import ImpalaEncoder

        self.backbone = ImpalaEncoder(input_channels=3, final_ln=True)
        self.rnn = nn.GRU(input_size=adim, hidden_size=512, num_layers=1)
        self.idm = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, adim))
        self.register_buffer("pmean", torch.zeros(3)); self.register_buffer("pstd", torch.ones(3))

    def enc(self, x):                                      # x (..., 3, 64, 64) in [0, 1]
        sh = x.shape[:-3]
        x = (x.reshape(-1, *x.shape[-3:]) - self.pmean[:, None, None]) / self.pstd[:, None, None]
        return self.backbone(x).encodings.reshape(*sh, 512)

    def step(self, h, a):                                  # h (1, B, 512), a (B, adim)
        _, h = self.rnn(a.unsqueeze(0), h)
        h = self.backbone.final_ln(h)
        return h

    def rollout(self, z0, acts):                           # z0 (B, 512), acts (B, T, adim) -> (B, T, 512)
        h = z0.unsqueeze(0).contiguous(); out = []
        for t in range(acts.shape[1]):
            h = self.step(h, acts[:, t]); out.append(h[0])
        return torch.stack(out, 1)

    def loss(self, x, a):
        """x (B, L+1, 3, H, W), a (B, L, adim). objectives/vicreg.py + idm.py, time-major as in the original."""
        hp = self.HP
        z = self.enc(x).transpose(0, 1)                    # (T, B, D)
        pred = self.rollout(z[0], a).transpose(0, 1)       # (L, B, D)
        sim = (z[1:] - pred).pow(2).mean()
        sim_t = (z[1:] - z[:-1]).pow(2).mean()

        def std_l(v):                                      # v (T', B, D): per-time std across batch
            v = v - v.mean(1, keepdim=True)
            return F.relu(1.0 - torch.sqrt(v.var(1) + 1e-4)).mean(-1)

        def cov_l(v):
            Bn, D = v.shape[1], v.shape[-1]
            v = v - v.mean(1, keepdim=True)
            c = torch.einsum("bki,bkj->bij", v, v) / (Bn - 1)
            diag = torch.einsum("bii->bi", c).pow(2).sum(-1)
            return (c.pow(2).sum((-1, -2)) - diag) / D / (D - 1)

        std0, cov0 = std_l(z[:1]).mean(), cov_l(z[:1]).mean()
        std_t = std_l(z[1:].transpose(0, 1)).mean()        # across time within each sequence
        vic = hp["sim_coeff"] * sim + hp["std_coeff"] * std0 + hp["cov_coeff"] * cov0 + hp["std_coeff_t"] * std_t \
            + hp["sim_coeff_t"] * sim_t
        ap = self.idm(torch.cat([z[:-1], z[1:]], -1).flatten(0, 1))
        idm = F.mse_loss(ap, a.transpose(0, 1).flatten(0, 1))
        tot = vic + hp["idm_coeff"] * idm
        return tot, dict(sim=sim.item(), std=std0.item(), cov=cov0.item(), std_t=std_t.item(), sim_t=sim_t.item(),
                         idm=idm.item())

    @torch.no_grad()
    def plan_cost(self, x0, g, cand):
        """x0, g (B, 3, H, W); cand (B, S, H, adim) -> (B, S)"""
        B, S, Hh, A = cand.shape
        z0, zg = self.enc(x0), self.enc(g)
        zp = self.rollout(z0[:, None].expand(B, S, -1).reshape(B * S, -1), cand.reshape(B * S, Hh, A))[:, -1]
        return (zp.reshape(B, S, -1) - zg[:, None]).pow(2).sum(-1)


def _dreamer_mods():
    import networks
    torch.distributions.Distribution.set_default_validate_args(False)   # arg checks sync the GPU every step
    return networks


class Dreamer(nn.Module):
    """dreamerv3-torch WorldModel with the image decoder only (configs.yaml defaults: dyn 512/512, stoch 32 x 32
    discrete, cnn_depth 32, k 4, minres 4, SiLU + norm, kl_free 1, dyn_scale 0.5, rep_scale 0.1, unimix 0.01,
    initial learned, Adam lr 1e-4 eps 1e-8, grad clip 1000). Action input at step t = block executed between
    frames t-1 and t (zeros + is_first at t = 0), as in the dreamerv3-torch replay convention."""

    HP = dict(lr=1e-4, eps=1e-8, clip=1000.0, kl_free=1.0, dyn_scale=0.5, rep_scale=0.1, batch=48, n_steps=19)

    def __init__(self, adim, device="cuda"):
        super().__init__()
        networks = _dreamer_mods()
        self.encoder = networks.ConvEncoder((RES, RES, 3), 32, "SiLU", True, 4, 4)
        E = self.encoder.outdim
        self.dynamics = networks.RSSM(32, 512, 512, 1, 32, "SiLU", True, "none", "sigmoid2", 0.1, 0.01, "learned",
                                      adim, E, device)
        feat = 32 * 32 + 512
        self.decoder = networks.ConvDecoder(feat, (3, RES, RES), 32, "SiLU", True, 4, 4, outscale=1.0,
                                            cnn_sigmoid=False)
        self.embed_head = nn.Sequential(nn.Linear(feat, 1024), nn.LayerNorm(1024), nn.SiLU(),
                                        nn.Linear(1024, 1024), nn.LayerNorm(1024), nn.SiLU(), nn.Linear(1024, E))
        self.adim = adim

    def enc(self, x):                                       # x (..., 3, H, W) in [0, 1] -> embed
        return self.encoder(x.movedim(-3, -1).clone())

    def loss(self, x, a):
        hp = self.HP
        B, T = x.shape[:2]
        embed = self.enc(x)                                 # (B, T, E)
        act = torch.cat([torch.zeros_like(a[:, :1]), a], 1)  # (B, T, adim)
        post, prior = self.observe(embed, act)
        kl_loss, kl_value, dyn_loss, rep_loss = self.dynamics.kl_loss(post, prior, hp["kl_free"], hp["dyn_scale"],
                                                                       hp["rep_scale"])
        feat = self.dynamics.get_feat(post)
        rec = self.decoder(feat)                            # (B, T, H, W, C)
        img_loss = (rec - x.movedim(-3, -1)).pow(2).sum((-1, -2, -3))
        # LEXA-style embedding head (stop-gradient both ways; does not shape the world model)
        eh = (self.embed_head(feat.detach()) - embed.detach()).pow(2).mean(-1)
        tot = (img_loss + kl_loss).mean() + eh.mean()
        return tot, dict(img=img_loss.mean().item(), kl=kl_value.mean().item(), dyn=dyn_loss.mean().item(),
                         rep=rep_loss.mean().item(), eh=eh.mean().item())

    def _post(self, prior, e):
        d = self.dynamics
        stats = d._suff_stats_layer("obs", d._obs_out_layers(torch.cat([prior["deter"], e], -1)))
        return {"stoch": d.get_dist(stats).sample(), "deter": prior["deter"], **stats}

    def observe(self, embed, act):
        """= RSSM.observe for sequences that all start with is_first at t = 0 (initial state, zero action), written
        without the per-step host syncs of obs_step."""
        d = self.dynamics
        B, T = embed.shape[:2]
        st = d.initial(B); posts, priors = [], []
        for t in range(T):
            pr = d.img_step(st, act[:, t] if t else torch.zeros_like(act[:, 0]))
            st = self._post(pr, embed[:, t])
            posts.append(st); priors.append(pr)
        stack = lambda L: {k: torch.stack([x[k] for x in L], 1) for k in L[0]}
        return stack(posts), stack(priors)

    @torch.no_grad()
    def plan_cost(self, x0, g, cand):
        """Posterior from the 1 context frame, imagine the candidate blocks with the prior mode (deterministic),
        cost = || embed_head(feat_T) - encoder(goal) ||^2."""
        B, S, Hh, A = cand.shape
        e0, eg = self.enc(x0), self.enc(g)                  # (B, E)
        is_first = torch.ones(B, device=x0.device)
        post, _ = self.dynamics.obs_step(None, None, e0, is_first, sample=False)
        st = {k: v[:, None].expand(B, S, *v.shape[1:]).reshape(B * S, *v.shape[1:]) for k, v in post.items()}
        c = cand.reshape(B * S, Hh, A)
        for t in range(Hh):
            st = self.dynamics.img_step(st, c[:, t], sample=False)
        f = self.dynamics.get_feat(st)
        return (self.embed_head(f).reshape(B, S, -1) - eg[:, None]).pow(2).sum(-1)


def build(name, action_dim, device):
    if name == "dreamer":
        return Dreamer(action_dim * BLOCK, device=device)
    if name == "pldm":
        return PLDM(action_dim * BLOCK)
    raise ValueError(f"Unknown baseline: {name}")
