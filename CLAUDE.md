# CLAUDE.md – na-ionbench

Project: benchmark and screening pipeline for sodium solid electrolytes with universal ML interatomic potentials. Owner: Muhammet Köse (materials engineer, Python). Answer him in Turkish; keep code, comments and commit messages in English.

## Machine
- Mac Studio, Apple Silicon. Everything runs locally; no cloud GPUs.
- Use float32 everywhere (MPS has no float64). Default device is CPU: it beat MPS for mace-mp-small up to 1000 atoms (`results/2026-12-13_speed-benchmark.md`). Use `--device mps` only after benchmarking it for the model and cell size at hand.
- Runs longer than ~10 minutes: start them in the background with `nohup … > runs/<name>.log 2>&1 &`, tell the user how to check progress, and never block on them.

## Science rules
- A diffusion result counts only if the Na mean squared displacement is ≥ 5 Å² (the code flags this). Never report σ or Ea from unconverged runs.
- Arrhenius fits need ≥ 3 converged temperatures.
- Hydrogen-rich systems (hydroborates): timestep 0.5 fs.
- Use ≥ 2×2×2 supercells for production numbers; 1×1×1 only for smoke tests.
- Every row in `data/experimental_reference.csv` must carry a source. Never add a value from memory; mark approximate values as such.
- Calibration targets (week 1–2): o-NBH Na3(B12H12)(BH4) σ_RT 4.6 mS/cm, Ea 0.13 eV (short range) and 0.23 eV (long range); Na2B12H12 high-T phase ≈0.1 S/cm at 400–500 K (verify against Udovic et al.).

## Workflow
- `conda activate na-ionbench`; run `pytest -q` before every commit.
- Small, focused commits; push to `github.com/masumkose/na-ionbench`.
- Results go in `runs/` (git-ignored). Summaries worth keeping go in `results/<date>_<topic>.md` with the command used.
- Roadmap and status live in README.md; update the status line when a week's goal is met.
