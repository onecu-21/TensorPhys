"""Export a big.py checkpoint as fp16 safetensors and measure what the fp16 rounding costs.
Usage: python export_big.py <checkpoint.pt> <out.safetensors> <width> <blocks>
"""
import json
import sys

import torch
from safetensors.torch import save_file

import big
from sim import DT, EPS, MAX_N


def evaluate(state, width, blocks):
    model = big.BigPairNet(width, blocks).to("cuda")
    model.load_state_dict({k: v.float() for k, v in state.items()})
    model.eval()
    report = big.evaluate_fp32(model)
    del model
    torch.cuda.empty_cache()
    return report


def main(ckpt_path, out_path, width, blocks):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    half = {k: v.half().contiguous() for k, v in ckpt["model"].items()}
    save_file(half, out_path, metadata={
        "format": "TensorPhys BigPairNet", "width": str(width), "blocks": str(blocks), "dt": str(DT),
        "eps": str(EPS), "maxBodies": str(MAX_N), "iters": str(ckpt["iter"]),
        "params": str(sum(v.numel() for v in half.values())),
    })
    report = {"fp32": evaluate(ckpt["model"], width, blocks), "fp16": evaluate(half, width, blocks)}
    print(json.dumps({k: {n: {s: r[n][s]["median"] for s in (1, 50, 200)} for n in (3, 8)} for k, r in report.items()}, indent=1))
    return report


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
