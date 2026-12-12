# TensorPhys

English · [한국어](README.ko-KR.md)

A neural surrogate model trained on N-body data generated with RK4. https://onecu-21.github.io/TensorPhys/

```
.venv/Scripts/python train.py        # generate data + train + export web/public/weights.json
node check.mjs                       # check that JS inference/RK4 matches Python
git push                             # pushing to main deploys to GitHub Pages (web/public)
```

Install PyTorch from the CUDA wheels: `pip install torch --index-url https://download.pytorch.org/whl/cu130`, `pip install numpy`

## JSON input and output

There is no server API; inference runs in the browser. Use the input box on the page, or call `predict(model, input)` in `web/public/nbody.js`.

```json
{ "bodies": [ {"m":1,"p":[-0.6,0],"v":[0,-0.6]}, {"m":1,"p":[0.6,0],"v":[0,0.6]} ],
  "steps": 100, "every": 20, "compare": true }
```

- 2–8 bodies, p/v in 2D or 3D, steps 1–2000 (1 step = 0.025)
- With compare=true, the RK4 result for the same conditions (`rk4`) is returned too
- G=1, softening 0.15. See `metrics.json` for accuracy

## Benchmarks

- `bench.py`: comparison of training methods → `bench/results.md`
- `sweep.py`: comparison of PairNet sizes → `bench/sweep.md`

For gravitational N-body, numerical integration without AI (RK4 ×2, Leapfrog ×4) was more accurate than every learned model.

## 1B model

A PairNet with 1.007B parameters (`big.py`). Too large to deploy in a browser, so it is provided as a GitHub Release and run with `predict.py`.
It is less accurate than the deployed 5K-parameter model.


## C++ / oneAPI (SYCL)

`cpp/tensorphys.cpp`: the same 5K-parameter model as the web, with the same JSON input and output (float32).

```bash
bash cpp/build.sh                                            # needs icpx
source /opt/intel/oneapi/setvars.sh
cpp/build/tensorphys web/public/weights.json < input.json
node cpp/check.mjs                                           # compare output with the browser implementation
```

Given an array `[{...}, {...}]`, several systems are computed in parallel. The device is SYCL's default choice (change it with `ONEAPI_DEVICE_SELECTOR`).
This build was checked only on a CPU (Core Ultra 5 250K Plus). With a batch of 1000 systems: about 830K system-steps/s for 3 bodies, about 110K for 8.

### GPU (RTX 5070 / Intel integrated graphics)

`cpp/build-gpu.sh`: builds SPIR-V + NVIDIA sm_120 into one binary. Intel oneAPI 2026.2 has no NVIDIA support, so it uses
an `intel/llvm` nightly (which includes the CUDA adapter) and pip's `nvidia-cuda-nvcc` and `nvidia-nvvm` (ptxas, libdevice).
Select the device with `ONEAPI_DEVICE_SELECTOR=cuda:gpu` / `level_zero:gpu`. The output differs from the browser implementation by less than 1e-5 on both devices.

| Device | system-steps/s (3 bodies / 8 bodies, batch of 20K systems) |
|---|---|
| RTX 5070 | about 28.4M / about 4.75M |
| Intel integrated graphics | about 690K / about 80K |
| CPU (Core Ultra 5 250K Plus) | about 720K / about 80K |

