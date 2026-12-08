"""Generate RK4 data, train PairNet, evaluate on unseen systems, export for the web."""
import json
import math
import pathlib
import time

import torch

from model import PairNet
from sim import DT, EPS, MAX_N, make_dataset, random_systems, rk4_step

ROOT = pathlib.Path(__file__).parent
ITERS = 30000
BATCH = 2048


def loss_fn(model, batch):
    x, v, m, dq, dv = batch
    pq, pv = model(x, v, m)
    present = m > 0
    ev = (pv - dv).norm(dim=-1) / (dv.norm(dim=-1) + 0.3 * DT)
    eq = (pq - dq).norm(dim=-1) / (dq.norm(dim=-1) + 0.15 * DT * DT)
    return ((ev + 0.3 * eq) * present).sum() / present.sum()


def energy(x, v, m):
    kinetic = 0.5 * (m * (v * v).sum(-1)).sum(1)
    r = x[:, None] - x[:, :, None]
    inv = ((r * r).sum(-1) + EPS * EPS).rsqrt()
    pair = m[:, None] * m[:, :, None] * inv
    potential = -torch.triu(pair, 1).sum((1, 2))
    return kinetic + potential, kinetic - potential


@torch.no_grad()
def rollout_eval(model, device, n, steps=200, count=500):
    gen = torch.Generator(device).manual_seed(999 + n)
    x, v, m = random_systems(count, gen, device, n=n)
    tx, tv, px, pv = x, v, x, v
    e0, scale = energy(x, v, m)
    report = {}
    for step in range(1, steps + 1):
        q, w = rk4_step(tx, tv, m)
        tx, tv = tx + tv * DT + q, tv + w
        q, w = model(px, pv, m)
        px, pv = px + pv * DT + q, pv + w
        if step in (1, 10, 50, 100, 200):
            err = (px - tx).norm(dim=-1)[:, :n].mean(1)
            drift = (energy(px, pv, m)[0] - e0).abs() / scale
            report[step] = {
                "median_position_error": err.median().item(),
                "p90_position_error": err.quantile(0.9).item(),
                "median_energy_drift": drift.median().item(),
            }
    return report


def main():
    device = "cuda"
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    t0 = time.time()
    data = make_dataset(40000, 40, 3, seed=1, device=device)
    val = make_dataset(2000, 40, 3, seed=2, device=device)
    print(f"data: {len(data[0])} train / {len(val[0])} val samples, {time.time() - t0:.0f}s", flush=True)

    model = PairNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=ITERS, pct_start=0.05)
    for it in range(1, ITERS + 1):
        idx = torch.randint(len(data[0]), (BATCH,), device=device)
        loss = loss_fn(model, [t[idx] for t in data])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 3000 == 0:
            with torch.no_grad():
                v = sum(loss_fn(model, [t[k:k + 8000] for t in val]).item() for k in range(0, 80000, 8000)) / 10
            print(f"iter {it}: train {loss.item():.4f} val {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if math.isnan(v):
                raise SystemExit("diverged")

    torch.save(model.state_dict(), ROOT / "model.pt")
    metrics = {f"n={n}": rollout_eval(model, device, n) for n in (2, 3, 5, 8)}
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    layers = [l for l in model.net if isinstance(l, torch.nn.Linear)]
    weights = {
        "dt": DT, "eps": EPS, "maxBodies": MAX_N,
        "layers": [{"w": l.weight.cpu().tolist(), "b": l.bias.cpu().tolist()} for l in layers],
    }
    out = ROOT / "web" / "public"
    out.mkdir(parents=True, exist_ok=True)
    (out / "weights.json").write_text(json.dumps(weights, separators=(",", ":")))

    # Reference values so the JavaScript port can be checked against PyTorch and the Python RK4.
    gen = torch.Generator(device).manual_seed(5)
    x, v, m = random_systems(3, gen, device, n=5)
    x, v, m = x[:, :5], v[:, :5], m[:, :5]
    tq, tv = rk4_step(x, v, m)
    # Full precision for the model reference: the TF32 matmuls used in training are too coarse.
    x, v, m = x.double(), v.double(), m.double()
    with torch.no_grad():
        pq, pv = model.double()(x, v, m)
    fixture = {k: t.cpu().tolist() for k, t in
               dict(x=x, v=v, m=m, aiX=x + v * DT + pq, aiV=v + pv, rkX=x + v * DT + tq, rkV=v + tv).items()}
    (ROOT / "fixture.json").write_text(json.dumps(fixture))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
