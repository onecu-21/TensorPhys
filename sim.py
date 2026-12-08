"""Softened gravitational N-body (G=1), integrated with RK4, batched on the GPU."""
import torch

EPS = 0.15      # Plummer softening
DT = 0.025      # one model step
SUBSTEPS = 10   # RK4 steps per model step
MAX_N = 8


def accel(x, m):
    r = x[:, None, :, :] - x[:, :, None, :]          # r[b,i,j] = x_j - x_i
    inv = ((r * r).sum(-1) + EPS * EPS) ** -1.5
    return ((m[:, None, :] * inv)[..., None] * r).sum(2)


def rk4_step(x, v, m, dt=DT, substeps=SUBSTEPS):
    """Advance by dt. Returns (dq, dv) where x_new = x + v*dt + dq and v_new = v + dv.

    Increments are accumulated separately so float32 does not lose the small parts.
    """
    h = dt / substeps
    dq = torch.zeros_like(x)
    dv = torch.zeros_like(v)
    for k in range(substeps):
        cx = x + v * (k * h) + dq
        cv = v + dv
        a1 = accel(cx, m)
        a2 = accel(cx + 0.5 * h * cv, m)
        a3 = accel(cx + 0.5 * h * cv + 0.25 * h * h * a1, m)
        a4 = accel(cx + h * cv + 0.5 * h * h * a2, m)
        dq = dq + h * dv + h * h / 6 * (a1 + a2 + a3)
        dv = dv + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
    return dq, dv


def random_systems(count, gen, device, n=None):
    """Random 3D systems padded to MAX_N. Absent bodies have mass 0."""
    def rand(*shape):
        return torch.rand(*shape, generator=gen, device=device)

    if n is None:
        n = torch.randint(2, MAX_N + 1, (count, 1), generator=gen, device=device)
    else:
        n = torch.full((count, 1), n, device=device)
    present = torch.arange(MAX_N, device=device)[None] < n
    m = (0.2 + 1.8 * rand(count, MAX_N)) * present
    scale = 0.3 + 1.5 * rand(count, 1, 1)
    x = (2 * rand(count, MAX_N, 3) - 1) * scale
    v = torch.randn(count, MAX_N, 3, generator=gen, device=device)
    v = v * (0.7 * rand(count, 1, 1) * (m.sum(1)[:, None, None] / scale).sqrt() / 1.7)
    # Half of the systems are planar, because the web demo is 2D.
    flat = rand(count, 1, 1) < 0.5
    keep = torch.ones(count, 1, 3, device=device)
    keep[..., 2] = (~flat[:, :, 0]).float()
    x, v = x * keep, v * keep
    total = m.sum(1)[:, None, None]
    x = x - (m[..., None] * x).sum(1, keepdim=True) / total
    v = v - (m[..., None] * v).sum(1, keepdim=True) / total
    return x, v, m


def make_dataset(systems, snapshots, stride, seed, device):
    """RK4 trajectories sampled every `stride` model steps -> (x, v, m, dq, dv)."""
    gen = torch.Generator(device).manual_seed(seed)
    x, v, m = random_systems(systems, gen, device)
    out = []
    for _ in range(snapshots):
        dq, dv = rk4_step(x, v, m)
        out.append((x, v, m, dq, dv))
        for _ in range(stride):
            q, w = rk4_step(x, v, m, substeps=SUBSTEPS)
            x, v = x + v * DT + q, v + w
    return [torch.cat(t) for t in zip(*out)]
