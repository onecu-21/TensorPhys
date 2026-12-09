"""PairNet size sweep: same data and recipe as the deployed model, only width/depth change."""
import copy
import json
import subprocess
import time

import torch

from bench import DEV, OUT, QUICK, WidePairNet, evaluate, fit, speed
from sim import DT, EPS, MAX_N, make_dataset

CONFIGS = [(8, 3), (16, 3), (32, 3), (48, 3), (96, 3), (192, 3), (48, 2), (48, 5)]


def main():
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    data = make_dataset(40000, 40, 3, seed=1, device=DEV)
    val = make_dataset(2000, 40, 3, seed=2, device=DEV)
    results = {}
    for hidden, depth in CONFIGS:
        name = f"h{hidden}_d{depth}"
        path = OUT / f"sweep_{name}.pt"
        model = WidePairNet(hidden, depth).to(DEV)
        if path.exists():
            model.load_state_dict(torch.load(path))
        else:
            t0 = time.time()
            fit(model, data, val, 30000, 4e-3, name)
            print(f"{name}: trained in {time.time() - t0:.0f}s", flush=True)
            torch.save(model.state_dict(), path)
        model.eval()
        layers = [l for l in model.net if isinstance(l, torch.nn.Linear)]
        weights = OUT / f"js_{name}.json"
        weights.write_text(json.dumps({"dt": DT, "eps": EPS, "maxBodies": MAX_N, "layers": [
            {"w": l.weight.tolist(), "b": l.bias.tolist()} for l in layers]}))
        js = json.loads(subprocess.run(["node", "jsbench.mjs", str(weights)], capture_output=True, text=True, check=True).stdout)
        results[name] = {"hidden": hidden, "depth": depth, "params": sum(p.numel() for p in model.parameters()),
                         "gpu_ms_per_step_4096x8": speed(model), "js_us_per_step": js,
                         "eval": evaluate(copy.deepcopy(model).double())}
        print(f"evaluated {name}", flush=True)
    (OUT / "sweep.json").write_text(json.dumps(results, indent=1))

    lines = ["| hidden | depth | params | JS us/step n=3 | JS us/step n=8 | n=3 t=0.025 | n=3 t=1.25 | n=3 t=5 | n=8 t=1.25 | n=8 t=5 |",
             "|---" * 10 + "|"]
    for r in results.values():
        e = r["eval"]
        lines.append(f"| {r['hidden']} | {r['depth']} | {r['params']} | {r['js_us_per_step']['3']:.1f} | "
                     f"{r['js_us_per_step']['8']:.1f} | " + " | ".join(
                         f"{e[n][s]['median']:.2g}" for n, s in ((3, 1), (3, 50), (3, 200), (8, 50), (8, 200))) + " |")
    table = "\n".join(lines)
    (OUT / "sweep.md").write_text("Median position error vs RK4 reference, 1000 unseen systems.\n\n" + table + "\n")
    print(table)


if __name__ == "__main__":
    main()
