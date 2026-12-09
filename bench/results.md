Median position error vs RK4 reference (10 substeps), 1000 unseen systems.

| method | params | GPU ms/step | n=3 t=1.25 | n=3 t=5 | n=8 t=1.25 | n=8 t=5 | energy drift n=3 t=5 |
|---|---|---|---|---|---|---|---|
| RK4 x1 (no AI) | 0 | 0.77 | 0.0016 | 0.11 | 0.032 | 0.83 | 0.013 |
| RK4 x2 (no AI) | 0 | 1.51 | 6.8e-05 | 0.005 | 0.0011 | 0.54 | 0.00067 |
| Leapfrog x1 (no AI) | 0 | 0.36 | 0.0042 | 0.18 | 0.087 | 1 | 0.013 |
| Leapfrog x4 (no AI) | 0 | 0.98 | 8.4e-05 | 0.0019 | 0.0013 | 0.56 | 2.7e-05 |
| PairNet (deployed) | 5140 | 0.97 | 0.0016 | 0.082 | 0.029 | 0.86 | 0.0058 |
| PairNet wide h=128 | 34180 | 2.22 | 0.0011 | 0.057 | 0.027 | 0.86 | 0.0048 |
| GNN 2-round message passing | 21796 | 2.60 | 0.00083 | 0.035 | 0.018 | 0.78 | 0.003 |
| Flat MLP (no structure) | 841776 | 0.48 | 0.093 | 0.97 | 0.68 | 2.6 | 0.17 |
| Learned force + leapfrog x2 | 4897 | 5.75 | 0.0014 | 0.03 | 0.013 | 0.76 | 0.00025 |
| PairNet + rollout fine-tune | 5140 | 1.35 | 0.0018 | 0.095 | 0.03 | 0.82 | 0.012 |
| PairNet + DAgger | 5140 | 1.37 | 0.0015 | 0.086 | 0.029 | 0.85 | 0.0072 |
| Chaos floor: RK4 from x+1e-6 | 0 | - | 3.1e-06 | 5.3e-05 | 2e-05 | 0.2 | 2.4e-07 |
