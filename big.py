"""~1B-parameter PairNet. Same data and output head as the deployed model, residual MLP inside.

Fits a 12 GB GPU with fp32 weights + Adafactor (factored optimizer state) + TF32 matmuls.
Checkpoints every SAVE_EVERY iterations to bench/<TAG>_ckpt.pt and resumes from it.
Usage: python big.py [width] [blocks] [iters] [lr]
"""
import copy
import json
import os
import sys
import time

import torch
from torch import nn

from bench import OUT, impulses, pairs, reference, BODY_COUNTS, CHECKPOINTS
from model import PairNet
from sim import DT, make_dataset, rk4_step
from train import energy, loss_fn

DEV = "cuda"
ARGS = sys.argv[1:] if __name__ == "__main__" else []  # importable without CLI arguments
WIDTH = int(ARGS[0]) if len(ARGS) > 0 else 8192
BLOCKS = int(ARGS[1]) if len(ARGS) > 1 else 15
ITERS = int(ARGS[2]) if len(ARGS) > 2 else 5000
LR = float(ARGS[3]) if len(ARGS) > 3 else 1e-2
BATCH = 64            # systems per iteration (x28 pairs each)
SAVE_EVERY = 500
TAG = f"big_w{WIDTH}_b{BLOCKS}_lr{LR:g}"


class Block(nn.Module):
    def __init__(self, width, blocks):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.lin = nn.Linear(width, width)
        with torch.no_grad():
            self.lin.weight *= 1 / blocks ** 0.5
            self.lin.bias.zero_()

    def forward(self, h):
        return h + torch.nn.functional.silu(self.lin(self.norm(h)))


class BigPairNet(nn.Module):
    def __init__(self, width, blocks):
        super().__init__()
        self.inp = nn.Linear(4, width)
        self.blocks = nn.Sequential(*[Block(width, blocks) for _ in range(blocks)])
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 4)
        with torch.no_grad():
            self.out.weight *= 0.01
            self.out.bias.zero_()

    def forward(self, x, v, m):
        i, j, r, w, mi, mj, f = pairs(x, v, m)
        out = self.out(self.norm(self.blocks(self.inp(f))))
        return impulses(out, x, i, j, r, w, mi, mj)


@torch.no_grad()
def evaluate_fp32(step, count=200):
    """Rollout in float32 on the first `count` reference systems (float64 eval of 1B is too slow)."""
    report = {}
    for n in BODY_COUNTS:
        (x, v, m), snaps = reference(n)
        x, v, m = x[:count].float(), v[:count].float(), m[:count].float()
        e0, scale = energy(x, v, m)
        rows = {}
        for s in range(1, max(CHECKPOINTS) + 1):
            q, w = step(x, v, m)
            x, v = x + v * DT + q, v + w
            if s in CHECKPOINTS:
                err = (x.double() - snaps[s][:count]).norm(dim=-1)[:, :n].mean(1).nan_to_num(1e3)
                drift = ((energy(x, v, m)[0] - e0).abs() / scale).nan_to_num(1e3)
                rows[s] = {"median": err.median().item(), "p90": err.quantile(0.9).item(),
                           "energy": drift.median().item()}
        report[n] = rows
    return report


def main():
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    model = BigPairNet(WIDTH, BLOCKS).to(DEV)
    params = sum(p.numel() for p in model.parameters())
    print(f"{TAG}: {params / 1e9:.3f}B params", flush=True)
    opt = torch.optim.Adafactor(model.parameters(), lr=LR, weight_decay=0.0)
    warmup = 500
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: min(1, (it + 1) / warmup) * 0.5 * (
        1 + torch.cos(torch.tensor(torch.pi * min(it, ITERS) / ITERS)).item()) + 0.02)
    ckpt_path = OUT / f"{TAG}_ckpt.pt"
    start, history = 0, []
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu")  # keep the copy off the GPU
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        start, history = ckpt["iter"], ckpt["history"]
        del ckpt
        print(f"resumed at iter {start}", flush=True)

    data = make_dataset(40000, 40, 3, seed=1, device=DEV)
    val = make_dataset(2000, 40, 3, seed=2, device=DEV)
    t0 = time.time()
    for it in range(start + 1, ITERS + 1):
        idx = torch.randint(len(data[0]), (BATCH,), device=DEV)
        loss = loss_fn(model, [t[idx] for t in data])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 100 == 0:
            rate = (time.time() - t0) / (it - start)
            print(f"iter {it}: loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{rate:.2f}s/it, eta {(ITERS - it) * rate / 3600:.1f}h, "
                  f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
        if it % SAVE_EVERY == 0 or it == ITERS:
            # Free the 4 GB of gradients and validate in training-sized batches, or the GPU spills into RAM.
            opt.zero_grad(set_to_none=True)
            pick = torch.arange(0, len(val[0]), 41, device=DEV)[:30 * BATCH]
            with torch.no_grad():
                v = sum(loss_fn(model, [t[pick[k:k + BATCH]] for t in val]).item() for k in range(0, len(pick), BATCH)) / 30
            history.append({"iter": it, "val": v})
            print(f"iter {it}: val {v:.4f}", flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "iter": it, "history": history}, f"{ckpt_path}.tmp")
            os.replace(f"{ckpt_path}.tmp", ckpt_path)  # a kill during saving keeps the previous checkpoint
            print(f"iter {it}: checkpoint saved", flush=True)

    del opt, sched
    torch.cuda.empty_cache()
    model.eval()
    base = PairNet().to(DEV)
    base.load_state_dict(torch.load(OUT.parent / "model.pt"))
    base.eval()
    results = {
        "params": params, "width": WIDTH, "blocks": BLOCKS, "iters": ITERS, "history": history,
        "eval_fp32_200_systems": {
            TAG: evaluate_fp32(model),
            "PairNet (deployed, 5k params)": evaluate_fp32(base),
            "RK4 x2 (no AI)": evaluate_fp32(lambda x, v, m: rk4_step(x, v, m, substeps=2)),
        },
    }
    (OUT / f"{TAG}.json").write_text(json.dumps(results, indent=1))
    for name, e in results["eval_fp32_200_systems"].items():
        print(name, " | ".join(f"n={n} t={s * DT:g}: {e[n][s]['median']:.2g}" for n in (3, 8) for s in (1, 50, 200)))


if __name__ == "__main__":
    main()
