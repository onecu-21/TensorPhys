"""TensorPhys 1B N-body model: JSON in, JSON out (same format as the web demo).

    pip install torch safetensors
    python predict.py tensorphys-1b-fp16.safetensors < input.json > output.json

input:  {"bodies": [{"m": 1, "p": [x, y, z], "v": [vx, vy, vz]}, ...], "steps": 100, "every": 20, "compare": true}
        2 to 8 bodies, G = 1, softening 0.15, one step = 0.025 time units.
output: {"dt", "softening", "G", "frames": [{"t", "bodies": [{"p", "v"}], "rk4": [...] if compare}]}

Uses CUDA when available (about 5 GB of GPU memory); on CPU a step takes about a second.
"""
import json
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.lin = nn.Linear(width, width)

    def forward(self, h):
        return h + nn.functional.silu(self.lin(self.norm(h)))


class BigPairNet(nn.Module):
    """A network per pair of bodies; outputs equal and opposite impulses (conserves momentum)."""

    def __init__(self, width, blocks, dt, eps):
        super().__init__()
        self.dt, self.eps = dt, eps
        self.inp = nn.Linear(4, width)
        self.blocks = nn.Sequential(*[Block(width) for _ in range(blocks)])
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 4)

    def forward(self, x, v, m):
        dt, n = self.dt, x.shape[1]
        i, j = torch.triu_indices(n, n, 1, device=x.device)
        r, w = x[:, j] - x[:, i], v[:, j] - v[:, i]
        mi, mj = m[:, i], m[:, j]
        f = torch.stack([
            torch.log((r * r).sum(-1) + self.eps ** 2),
            torch.asinh((r * w).sum(-1)),
            torch.log((w * w).sum(-1) + 0.01),
            torch.log(mi + mj + 0.01),
        ], -1)
        out = self.out(self.norm(self.blocks(self.inp(f))))
        s = torch.exp(out[..., 0:1].clamp(-12, 8))
        a, b, c = out[..., 1:2], out[..., 2:3], out[..., 3:4]
        kick = dt * s * (r + dt * a * w)
        drift = 0.5 * dt * dt * s * (b * r + dt * c * w)
        z = torch.zeros_like(x)
        dv = z.index_add(1, i, mj[..., None] * kick).index_add(1, j, -mi[..., None] * kick)
        dq = z.index_add(1, i, mj[..., None] * drift).index_add(1, j, -mi[..., None] * drift)
        return x + v * dt + dq, v + dv


def rk4(x, v, m, dt, eps, substeps=10):
    """Reference integrator the model was trained to imitate."""
    def accel(p):
        r = p[:, None, :, :] - p[:, :, None, :]
        inv = ((r * r).sum(-1) + eps * eps) ** -1.5
        return ((m[:, None, :] * inv)[..., None] * r).sum(2)

    h = dt / substeps
    for _ in range(substeps):
        k1x, k1v = v, accel(x)
        k2x, k2v = v + h / 2 * k1v, accel(x + h / 2 * k1x)
        k3x, k3v = v + h / 2 * k2v, accel(x + h / 2 * k2x)
        k4x, k4v = v + h * k3v, accel(x + h * k3x)
        x = x + h / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return x, v


def load(path, device):
    with safe_open(path, "pt") as f:
        meta = f.metadata()
    # Build without allocating, then adopt the loaded tensors, so only one fp32 copy ever exists.
    with torch.device("meta"):
        model = BigPairNet(int(meta["width"]), int(meta["blocks"]), float(meta["dt"]), float(meta["eps"]))
    state = load_file(path, device=device)
    for key in list(state):
        state[key] = state[key].float()
    model.load_state_dict(state, assign=True)
    model.max_bodies = int(meta["maxBodies"])
    return model.to(device).eval()


def vector(a):
    ok = isinstance(a, list) and len(a) in (2, 3) and all(isinstance(c, (int, float)) and abs(c) <= 100 for c in a)
    if not ok:
        raise ValueError("p and v must be lists of 2 or 3 numbers with |value| <= 100")
    return [float(c) for c in a] + [0.0] * (3 - len(a))


@torch.no_grad()
def predict(model, data, device):
    bodies, steps, every = data.get("bodies"), data.get("steps", 100), data.get("every", 1)
    if not isinstance(bodies, list) or not 2 <= len(bodies) <= model.max_bodies:
        raise ValueError(f"bodies must be a list of 2 to {model.max_bodies} items")
    if not all(isinstance(b, dict) and isinstance(b.get("m"), (int, float)) and 0 < b["m"] <= 10 for b in bodies):
        raise ValueError("each body needs m with 0 < m <= 10")
    if not (isinstance(steps, int) and 1 <= steps <= 2000 and isinstance(every, int) and every >= 1):
        raise ValueError("steps must be an integer 1..2000 and every a positive integer")
    tensor = lambda rows: torch.tensor([rows], dtype=torch.float32, device=device)
    x = tensor([vector(b["p"]) for b in bodies])
    v = tensor([vector(b["v"]) for b in bodies])
    m = torch.tensor([[float(b["m"]) for b in bodies]], device=device)
    rx, rv = x, v
    snapshot = lambda p, q: [{"p": a, "v": b} for a, b in zip(p[0].tolist(), q[0].tolist())]
    frames = []
    for step in range(1, steps + 1):
        x, v = model(x, v, m)
        if data.get("compare"):
            rx, rv = rk4(rx, rv, m, model.dt, model.eps)
        if step % every == 0 or step == steps:
            frame = {"t": step * model.dt, "bodies": snapshot(x, v)}
            if data.get("compare"):
                frame["rk4"] = snapshot(rx, rv)
            frames.append(frame)
    return {"dt": model.dt, "softening": model.eps, "G": 1, "frames": frames}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(sys.argv[1], device)
    print(json.dumps(predict(model, json.load(sys.stdin), device)))
