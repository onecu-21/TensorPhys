"""Pairwise interaction network. web/public/nbody.js must mirror forward()."""
import torch
from torch import nn

from sim import DT, EPS

HIDDEN = 48


class PairNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, 4),
        )
        with torch.no_grad():
            self.net[-1].weight *= 0.1
            self.net[-1].bias.zero_()

    def forward(self, x, v, m):
        n = x.shape[1]
        i, j = torch.triu_indices(n, n, 1, device=x.device)
        r = x[:, j] - x[:, i]
        w = v[:, j] - v[:, i]
        mi, mj = m[:, i], m[:, j]
        # Every feature is unchanged by swapping i and j, and by rotation.
        feat = torch.stack([
            torch.log((r * r).sum(-1) + EPS * EPS),
            torch.asinh((r * w).sum(-1)),
            torch.log((w * w).sum(-1) + 0.01),
            torch.log(mi + mj + 0.01),
        ], -1)
        out = self.net(feat)
        s = torch.exp(out[..., 0:1].clamp(-12, 8))
        a, b, c = out[..., 1:2], out[..., 2:3], out[..., 3:4]
        kick = DT * s * (r + DT * a * w)
        drift = 0.5 * DT * DT * s * (b * r + DT * c * w)
        dv = torch.zeros_like(x)
        dq = torch.zeros_like(x)
        # Equal and opposite impulses: total momentum is conserved by construction.
        dv = dv.index_add(1, i, mj[..., None] * kick).index_add(1, j, -mi[..., None] * kick)
        dq = dq.index_add(1, i, mj[..., None] * drift).index_add(1, j, -mi[..., None] * drift)
        return dq, dv
