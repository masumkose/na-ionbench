# na-ionbench

Benchmark and screening pipeline for **sodium solid electrolytes** with universal machine-learned interatomic potentials (MACE, Orb, CHGNet).

Give it a crystal structure; it relaxes the cell, runs molecular dynamics at several temperatures and reports the Na⁺ diffusion coefficient, ionic conductivity (Nernst–Einstein) and activation energy, with a warning whenever a run is too short to mean anything. A curated table of experimental conductivities (`data/experimental_reference.csv`) is the yardstick each model is scored against.

Status: v0.1, week 1 of 12. Runs on a laptop (Apple Silicon tested via CPU/MPS).

## Install (macOS, Apple Silicon)

```bash
conda env create -f environment.yml
conda activate na-ionbench
pytest -q            # 6 tests should pass
```

## Quick start

```bash
na-ionbench models                                   # list supported potentials
python scripts/benchmark_speed.py --models mace-mp-small --devices cpu mps
export MP_API_KEY=...                                # free key from materialsproject.org
python scripts/fetch_structure.py Na2B12H12
na-ionbench run structures/Na2B12H12_*.cif --supercell 2 2 2 \
    --temps 500 600 700 800 --dt 0.5 --steps 40000 --model mace-mp-small
na-ionbench analyze runs/mace-mp-small
```

Use `--dt 0.5` for hydrogen-rich systems such as hydroborates. A run whose Na mean squared displacement stays below 5 Å² is flagged as not converged and excluded from the Arrhenius fit.

## Roadmap

| Weeks | Goal |
|---|---|
| 1–2 | Speed benchmark; reproduce Na₂B₁₂H₁₂ and o-NBH (Ea 0.13 / 0.23 eV, σ_RT 4.6 mS/cm) |
| 3–6 | 15-material experimental dataset; compare MACE, Orb, CHGNet; kinisi error bars |
| 7–9 | Fine-tune on hydroborates or a small DFT validation set |
| 10–12 | Web dashboard, release, preprint |

## Layout

```
src/na_ionbench/   models.py · md.py · analysis.py · cli.py
scripts/           benchmark_speed.py · fetch_structure.py
data/              experimental_reference.csv (every row carries its source)
tests/             unit tests for the analysis maths
```

## License

MIT
