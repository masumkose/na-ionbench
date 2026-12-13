# Speed benchmark – mace-mp-small (2026-12-13)

Machine: Mac Studio, Apple M4 Max (14 cores, 36 GB), torch 2.15.0, float32.

Command:

```bash
python scripts/benchmark_speed.py --models mace-mp-small --devices cpu mps
```

Test cell: NaCl rocksalt supercells, Langevin NVT at 600 K, 1 fs, 50 timed steps after 5 warm-up steps.

| Device | Atoms | steps/s | ps/h at 1 fs | ps/h at 0.5 fs | MPS / CPU |
|---|---:|---:|---:|---:|---:|
| cpu | 64 | 37.75 | 135.9 | 68.0 | |
| cpu | 216 | 18.47 | 66.5 | 33.3 | |
| cpu | 512 | 9.06 | 32.6 | 16.3 | |
| cpu | 1000 | 5.31 | 19.1 | 9.6 | |
| mps | 64 | 25.22 | 90.8 | 45.4 | 0.67 |
| mps | 216 | 16.16 | 58.2 | 29.1 | 0.87 |
| mps | 512 | 8.27 | 29.8 | 14.9 | 0.91 |
| mps | 1000 | 4.60 | 16.6 | 8.3 | 0.87 |

MPS needed a loader fix: MACE-MP checkpoints are stored in float64 and
`torch.load(map_location="mps")` fails, so `models._load` now builds the model
on CPU in float32 and moves it to MPS. CPU and MPS agree on a rattled 64-atom
NaCl cell (|dE| = 0, max |dF| = 1e-6 eV/Å, max |dS| = 4e-9 eV/Å³).

Finding: for mace-mp-small up to 1000 atoms, CPU is faster than MPS on this
machine (MPS reaches 67–91 % of CPU speed). `device="auto"` was changed to
pick CUDA if available, otherwise CPU; MPS is now opt-in (`--device mps`).

Implication for a standard run on CPU (2 000 equilibration + 40 000 production
steps at 0.5 fs = 20 ps): about 38 min per temperature at 216 atoms and about
77 min at 512 atoms; four temperatures take about 2.5 h and 5 h respectively.
These are estimates from a short NaCl test (50 timed steps, one repeat), not
from a hydroborate run.
