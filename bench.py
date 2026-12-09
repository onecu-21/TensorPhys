"""Benchmark learned and numerical one-step integrators against the RK4 reference (10 substeps per dt).

Every method maps (x, v, m) -> (dq, dv) for one step of DT; all are rolled out from the same
unseen initial conditions in float64 and compared with the reference trajectory.
"""
import copy
import json
import os
import pathlib
import time

import torch
from torch import nn

from model import PairNet
from sim import DT, EPS, MAX_N, accel, make_dataset, random_systems, rk4_step
from train import energy, loss_fn

ROOT = pathlib.Path(__file__).parent
QUICK = bool(os.environ.get("BENCH_QUICK"))  # smoke test: tiny training, separate output
OUT = ROOT / ("bench_quick" if QUICK else "bench")
DEV = "cuda"
CHECKPOINTS = (1, 10, 50, 100, 200)
BODY_COUNTS = (2, 3, 5, 8)


def mlp(inputs, hidden, outputs, depth=3):
    layers, d = [], inputs
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    layers.append(nn.Linear(d, outputs))
    net = nn.Sequential(*layers)
    with torch.no_grad():
        net[-1].weight *= 0.1
        net[-1].bias.zero_()
    return net


def pairs(x, v, m):
    n = x.shape[1]
    i, j = torch.triu_indices(n, n, 1, device=x.device)
    r, w = x[:, j] - x[:, i], v[:, j] - v[:, i]
    mi, mj = m[:, i], m[:, j]
    f = torch.stack([
        torch.log((r * r).sum(-1) + EPS * EPS),
        torch.asinh((r * w).sum(-1)),
        torch.log((w * w).sum(-1) + 0.01),
        torch.log(mi + mj + 0.01),
    ], -1)
    return i, j, r, w, mi, mj, f


def impulses(out, x, i, j, r, w, mi, mj):
    """Same output head as model.PairNet: equal and opposite pair impulses."""
    s = torch.exp(out[..., 0:1].clamp(-12, 8))
    a, b, c = out[..., 1:2], out[..., 2:3], out[..., 3:4]
    kick = DT * s * (r + DT * a * w)
    drift = 0.5 * DT * DT * s * (b * r + DT * c * w)
    z = torch.zeros_like(x)
    dv = z.index_add(1, i, mj[..., None] * kick).index_add(1, j, -mi[..., None] * kick)
    dq = z.index_add(1, i, mj[..., None] * drift).index_add(1, j, -mi[..., None] * drift)
    return dq, dv


class WidePairNet(nn.Module):
    def __init__(self, hidden=128, depth=3):
        super().__init__()
        self.net = mlp(4, hidden, 4, depth)

    def forward(self, x, v, m):
        i, j, r, w, mi, mj, f = pairs(x, v, m)
        return impulses(self.net(f), x, i, j, r, w, mi, mj)


class MessagePassingGNN(nn.Module):
    """Two rounds: edges -> node context -> edges that also see both nodes' context."""

    def __init__(self, hidden=48):
        super().__init__()
        self.edge1 = mlp(4, hidden, hidden, depth=2)
        self.node = mlp(hidden + 1, hidden, hidden, depth=2)
        self.edge2 = mlp(4 + 2 * hidden, hidden, 4)

    def forward(self, x, v, m):
        i, j, r, w, mi, mj, f = pairs(x, v, m)
        h = self.edge1(f)
        pi, pj = (mi > 0).to(x.dtype)[..., None], (mj > 0).to(x.dtype)[..., None]
        agg = torch.zeros(*x.shape[:2], h.shape[-1], dtype=x.dtype, device=x.device)
        agg = agg.index_add(1, i, h * pj).index_add(1, j, h * pi)
        node = self.node(torch.cat([agg, torch.log(m + 0.01)[..., None]], -1))
        ni, nj = node[:, i], node[:, j]
        out = self.edge2(torch.cat([f, ni + nj, ni * nj], -1))
        return impulses(out, x, i, j, r, w, mi, mj)


class FlatMLP(nn.Module):
    """No physics structure: all padded bodies in, all increments out."""

    def __init__(self, hidden=512):
        super().__init__()
        self.net = mlp(MAX_N * 7, hidden, MAX_N * 6, depth=4)

    def forward(self, x, v, m):
        b = x.shape[0]
        out = self.net(torch.cat([x, v, m[..., None]], -1).reshape(b, -1)).reshape(b, MAX_N, 6)
        return 0.5 * DT * DT * out[..., 3:], DT * out[..., :3]


def leapfrog(acc, x, v, m, k):
    h = DT / k
    dq, dv = torch.zeros_like(x), torch.zeros_like(v)
    a = acc(x, m)
    for s in range(k):
        dv = dv + 0.5 * h * a
        dq = dq + h * dv
        a = acc(x + v * (h * (s + 1)) + dq, m)
        dv = dv + 0.5 * h * a
    return dq, dv


class LearnedForce(nn.Module):
    """Learn only the pair force law (a central, conservative force) and integrate with leapfrog."""

    def __init__(self, hidden=48, substeps=2):
        super().__init__()
        self.net = mlp(2, hidden, 1)
        self.k = substeps

    def acc(self, x, m):
        n = x.shape[1]
        i, j = torch.triu_indices(n, n, 1, device=x.device)
        r = x[:, j] - x[:, i]
        mi, mj = m[:, i], m[:, j]
        f = torch.stack([torch.log((r * r).sum(-1) + EPS * EPS), torch.log(mi + mj + 0.01)], -1)
        g = torch.exp(self.net(f).clamp(-12, 8)) * r
        z = torch.zeros_like(x)
        return z.index_add(1, i, mj[..., None] * g).index_add(1, j, -mi[..., None] * g)

    def forward(self, x, v, m):
        return leapfrog(self.acc, x, v, m, self.k)


class Numeric(nn.Module):
    def __init__(self, kind, k):
        super().__init__()
        self.kind, self.k = kind, k

    def forward(self, x, v, m):
        if self.kind == "rk4":
            return rk4_step(x, v, m, substeps=self.k)
        return leapfrog(accel, x, v, m, self.k)


def fit(model, data, val, iters, lr, name):
    iters = 50 if QUICK else iters
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=iters, pct_start=0.05)
    t0 = time.time()
    for it in range(1, iters + 1):
        idx = torch.randint(len(data[0]), (2048,), device=DEV)
        loss = loss_fn(model, [t[idx] for t in data])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % (iters // 5) == 0:
            with torch.no_grad():
                v = sum(loss_fn(model, [t[k:k + 8000] for t in val]).item() for k in range(0, 80000, 8000)) / 10
            print(f"  [{name}] iter {it}: train {loss.item():.4f} val {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return model


def rollout_finetune(model, data, iters=6000, horizon=10, batch=1024):
    iters = 1500 if QUICK else iters
    gen = torch.Generator(DEV).manual_seed(3)
    x, v, m = random_systems(8000, gen, DEV)
    xs, vs = [x], [v]
    for _ in range(120):
        q, w = rk4_step(x, v, m)
        x, v = x + v * DT + q, v + w
        xs.append(x)
        vs.append(v)
    X, V = torch.stack(xs, 1), torch.stack(vs, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    t0 = time.time()
    for it in range(1, iters + 1):
        b = torch.randint(len(m), (batch,), device=DEV)
        t = torch.randint(X.shape[1] - horizon, (batch,), device=DEV)
        px, pv, mm = X[b, t], V[b, t], m[b]
        present = mm > 0
        roll = 0
        for k in range(1, horizon + 1):
            q, w = model(px, pv, mm)
            px, pv = px + pv * DT + q, pv + w
            ex = torch.log1p((px - X[b, t + k]).norm(dim=-1) / 1e-3)
            ev = torch.log1p((pv - V[b, t + k]).norm(dim=-1) / 3e-3)
            roll = roll + ((ex + ev) * present).sum() / present.sum()
        idx = torch.randint(len(data[0]), (2048,), device=DEV)
        loss = roll / horizon + loss_fn(model, [d[idx] for d in data])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 1500 == 0:
            print(f"  [rollout] iter {it}: loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    return model


def dagger(model, data, val, rounds=3, iters=4000):
    for r in range(rounds):
        gen = torch.Generator(DEV).manual_seed(100 + r)
        x, v, m = random_systems(20000, gen, DEV)
        new = []
        with torch.no_grad():
            for s in range(1, 121):
                q, w = model(x, v, m)
                x, v = x + v * DT + q, v + w
                if s % 6 == 0:
                    ok = torch.isfinite(x).all((1, 2)) & torch.isfinite(v).all((1, 2)) & (x.abs().amax((1, 2)) < 20)
                    tq, tv = rk4_step(x[ok], v[ok], m[ok])
                    new.append((x[ok], v[ok], m[ok], tq, tv))
        data = [torch.cat([d, *n]) for d, n in zip(data, zip(*new))]
        print(f"  [dagger] round {r + 1}: {len(data[0])} samples", flush=True)
        fit(model, data, val, iters, 5e-4, f"dagger{r + 1}")
    return model


_truth = {}


def reference(n):
    """Reference trajectory (float64) at the checkpoints, cached."""
    if n not in _truth:
        gen = torch.Generator(DEV).manual_seed(999 + n)
        x, v, m = (t.double() for t in random_systems(1000, gen, DEV, n=n))
        start = (x, v, m)
        snaps = {}
        for step in range(1, max(CHECKPOINTS) + 1):
            q, w = rk4_step(x, v, m)
            x, v = x + v * DT + q, v + w
            if step in CHECKPOINTS:
                snaps[step] = x
        _truth[n] = (start, snaps)
    return _truth[n]


@torch.no_grad()
def evaluate(step, perturb=0.0):
    report = {}
    for n in BODY_COUNTS:
        (x, v, m), snaps = reference(n)
        if perturb:
            gen = torch.Generator(DEV).manual_seed(7)
            x = x + perturb * torch.randn(x.shape, generator=gen, device=DEV, dtype=x.dtype) * (m > 0)[..., None]
        e0, scale = energy(x, v, m)
        rows = {}
        for s in range(1, max(CHECKPOINTS) + 1):
            q, w = step(x, v, m)
            x, v = x + v * DT + q, v + w
            if s in CHECKPOINTS:
                err = (x - snaps[s]).norm(dim=-1)[:, :n].mean(1).nan_to_num(1e3)
                drift = ((energy(x, v, m)[0] - e0).abs() / scale).nan_to_num(1e3)
                rows[s] = {"median": err.median().item(), "p90": err.quantile(0.9).item(),
                           "energy": drift.median().item()}
        report[n] = rows
    return report


@torch.no_grad()
def speed(step):
    gen = torch.Generator(DEV).manual_seed(11)
    x, v, m = random_systems(4096, gen, DEV, n=MAX_N)
    for _ in range(5):
        step(x, v, m)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        step(x, v, m)
    torch.cuda.synchronize()
    return (time.time() - t0) / 50 * 1000


def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    data = make_dataset(40000, 40, 3, seed=1, device=DEV)
    val = make_dataset(2000, 40, 3, seed=2, device=DEV)

    base = PairNet().to(DEV)
    base.load_state_dict(torch.load(ROOT / "model.pt"))

    def trained(name, build):
        path = OUT / f"{name}.pt"
        model = build()
        if path.exists():
            model.load_state_dict(torch.load(path))
        else:
            t0 = time.time()
            model = train_fns[name](model)
            print(f"{name}: trained in {time.time() - t0:.0f}s", flush=True)
            torch.save(model.state_dict(), path)
        return model

    train_fns = {
        "wide": lambda m: fit(m, data, val, 30000, 3e-3, "wide"),
        "gnn2": lambda m: fit(m, data, val, 30000, 3e-3, "gnn2"),
        "flat": lambda m: fit(m, data, val, 30000, 1e-3, "flat"),
        "force": lambda m: fit(m, data, val, 15000, 3e-3, "force"),
        "rollout": lambda m: rollout_finetune(m, data),
        "dagger": lambda m: dagger(m, data, val),
    }
    from_base = lambda: copy.deepcopy(base)
    methods = {
        "RK4 x1 (no AI)": ("numeric", Numeric("rk4", 1)),
        "RK4 x2 (no AI)": ("numeric", Numeric("rk4", 2)),
        "Leapfrog x1 (no AI)": ("numeric", Numeric("leapfrog", 1)),
        "Leapfrog x4 (no AI)": ("numeric", Numeric("leapfrog", 4)),
        "PairNet (deployed)": ("learned", base),
        "PairNet wide h=128": ("learned", trained("wide", lambda: WidePairNet().to(DEV))),
        "GNN 2-round message passing": ("learned", trained("gnn2", lambda: MessagePassingGNN().to(DEV))),
        "Flat MLP (no structure)": ("learned", trained("flat", lambda: FlatMLP().to(DEV))),
        "Learned force + leapfrog x2": ("learned", trained("force", lambda: LearnedForce().to(DEV))),
        "PairNet + rollout fine-tune": ("learned", trained("rollout", from_base)),
        "PairNet + DAgger": ("learned", trained("dagger", from_base)),
    }

    results = {}
    for name, (kind, model) in methods.items():
        model.eval()
        params = sum(p.numel() for p in model.parameters())
        fast = speed(model)
        ref = copy.deepcopy(model).double()
        results[name] = {"kind": kind, "params": params, "gpu_ms_per_step_4096x8": fast, "eval": evaluate(ref)}
        print(f"evaluated {name}", flush=True)
    results["Chaos floor: RK4 from x+1e-6"] = {"kind": "reference", "params": 0, "gpu_ms_per_step_4096x8": None,
                                              "eval": evaluate(rk4_step, perturb=1e-6)}
    (OUT / "results.json").write_text(json.dumps(results, indent=1))

    lines = ["| method | params | GPU ms/step | " + " | ".join(
        f"n={n} t={s * DT:g}" for n in (3, 8) for s in (50, 200)) + " | energy drift n=3 t=5 |",
        "|---" * 8 + "|"]
    for name, r in results.items():
        cells = [f"{r['eval'][n][s]['median']:.2g}" for n in (3, 8) for s in (50, 200)]
        ms = "-" if r["gpu_ms_per_step_4096x8"] is None else f"{r['gpu_ms_per_step_4096x8']:.2f}"
        lines.append(f"| {name} | {r['params']} | {ms} | " + " | ".join(cells) + f" | {r['eval'][3][200]['energy']:.2g} |")
    table = "\n".join(lines)
    (OUT / "results.md").write_text("Median position error vs RK4 reference (10 substeps), 1000 unseen systems.\n\n" + table + "\n")
    print(table)


if __name__ == "__main__":
    main()
