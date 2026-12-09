"""CPU check of the released fp16 model: runs predict.py end to end and measures rollout error.
Usage: python verify.py tensorphys-1b-fp16.safetensors
"""
import json
import sys
import time

import torch

import predict
from model import PairNet
from sim import DT, EPS, random_systems

# (bodies, systems, error limit at t=1.25). Local fp32 results on a GPU: 0.0088 (n=3), 0.061 (n=8).
CASES = [(3, 48, 0.015), (8, 16, 0.12)]
STEPS = 50


@torch.no_grad()
def main(path):
    t0 = time.time()
    model = predict.load(path, "cpu")
    print(f"loaded {sum(p.numel() for p in model.parameters()) / 1e9:.3f}B params in {time.time() - t0:.0f}s", flush=True)

    example = {"bodies": [{"m": 1, "p": [-0.6, 0], "v": [0, -0.6]}, {"m": 1, "p": [0.6, 0], "v": [0, 0.6]}],
               "steps": 20, "every": 20, "compare": True}
    print("example output:", json.dumps(predict.predict(model, example, "cpu")), flush=True)

    small = PairNet()
    small.load_state_dict(torch.load("model.pt", map_location="cpu"))
    failed = False
    for n, count, limit in CASES:
        gen = torch.Generator().manual_seed(999 + n)
        x, v, m = (t[:, :n] for t in random_systems(count, gen, "cpu", n=n))
        big_x, big_v, small_x, small_v, true_x, true_v = x, v, x, v, x, v
        t0 = time.time()
        for _ in range(STEPS):
            big_x, big_v = model(big_x, big_v, m)
            q, w = small(small_x, small_v, m)
            small_x, small_v = small_x + small_v * DT + q, small_v + w
            true_x, true_v = predict.rk4(true_x, true_v, m, DT, EPS)
        err = lambda a: (a - true_x).norm(dim=-1).mean(1).median().item()
        ok = err(big_x) <= limit
        failed |= not ok
        print(f"n={n} t={STEPS * DT:g}, {count} systems: 1B {err(big_x):.4g} (limit {limit}) | "
              f"5k {err(small_x):.4g} | {'OK' if ok else 'FAIL'} ({time.time() - t0:.0f}s)", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(sys.argv[1])
