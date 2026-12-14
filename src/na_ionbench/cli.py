"""Command line: na-ionbench {run,analyze,models}."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import analysis
from .models import MODELS


def cmd_models(_args) -> None:
    for k, v in MODELS.items():
        print(f"{k:16s} {v}")


def cmd_run(a) -> None:
    from .md import MDSettings, load_structure, relax, run_md
    from .models import get_calculator

    calc, dev = get_calculator(a.model, a.device)
    print(f"model={a.model} device={dev}")
    atoms = load_structure(a.structure, tuple(a.supercell))
    print(f"{len(atoms)} atoms, formula {atoms.get_chemical_formula()}")
    if not a.no_relax:
        atoms = relax(atoms, calc)
        print("relaxed cell lengths (Å):", [round(float(x), 3) for x in atoms.cell.lengths()])
    out = Path(a.out) / a.model
    for T in a.temps:
        s = MDSettings(temperature_K=T, timestep_fs=a.dt, equil_steps=a.equil, prod_steps=a.steps,
                       sample_every=a.every, seed=a.seed)
        p = run_md(atoms, calc, s, out, species=a.species)
        meta = analysis.load_run(p)[3]
        print(f"T={T:.0f} K done: {meta['steps_per_second']:.1f} steps/s -> {p}")


def _json_safe(obj):
    """Convert numpy scalars to Python and NaN/inf to None, so the output is valid (strict) JSON."""
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def cmd_analyze(a) -> None:
    run_dir = Path(a.run_dir)
    files = sorted(run_dir.glob("T*K.npz"), key=lambda q: int(q.stem[1:-1]))
    if not files:
        raise SystemExit(f"no T<temp>K.npz files in {run_dir}; run `na-ionbench run` first")
    results, rows = [], []
    for p in files:
        pos, dt, vol, meta = analysis.load_run(p)
        r = analysis.diffusion_from_positions(pos, dt, meta["temperature_K"])
        # never report σ from an unconverged run
        sigma = (analysis.nernst_einstein_S_cm(r.D_cm2_s, meta["n_species"], vol, r.temperature_K)
                 if r.converged else None)
        results.append(r)
        rows.append({**r.__dict__, "sigma_S_cm": sigma, "n_carriers": meta["n_species"], "volume_A3": vol})
        flag = "" if r.converged else "  !! " + r.note
        s_txt = f"{sigma*1e3:.3g} mS/cm" if r.converged else "n/a"
        print(f"T={r.temperature_K:6.0f} K  D={r.D_cm2_s:.3e} ± {r.D_err_cm2_s:.1e} cm²/s  "
              f"σ={s_txt}  MSD={r.msd_final_A2:.1f} Å²  {r.duration_ps:.1f} ps{flag}")
    summary = {"runs": rows}
    try:
        fit = analysis.arrhenius(results)
        n, vol = rows[0]["n_carriers"], rows[0]["volume_A3"]
        s300 = analysis.nernst_einstein_S_cm(fit.D_at(300.0), n, vol, 300.0)
        summary["arrhenius"] = {**fit.__dict__, "sigma_300K_S_cm": s300}
        print(f"Ea = {fit.Ea_eV:.3f} ± {fit.Ea_err_eV:.3f} eV ; σ(300 K, extrapolated) = {s300*1e3:.3g} mS/cm")
    except ValueError as e:
        print("Arrhenius:", e)
    (run_dir / "summary.json").write_text(json.dumps(_json_safe(summary), indent=2, allow_nan=False))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="na-ionbench")
    sub = ap.add_subparsers(required=True)

    sub.add_parser("models", help="list supported potentials").set_defaults(fn=cmd_models)

    r = sub.add_parser("run", help="relax + NVT MD at several temperatures")
    r.add_argument("structure", help="CIF/POSCAR/extxyz file")
    r.add_argument("--model", default="mace-mp-small", choices=list(MODELS))
    r.add_argument("--device", default="auto", help="auto (CUDA, else CPU) | cpu | mps | cuda")
    r.add_argument("--supercell", type=int, nargs=3, default=[1, 1, 1])
    r.add_argument("--temps", type=float, nargs="+", default=[500, 600, 700, 800])
    r.add_argument("--dt", type=float, default=1.0, help="timestep in fs (0.5 for H-rich systems)")
    r.add_argument("--equil", type=int, default=2000)
    r.add_argument("--steps", type=int, default=20000)
    r.add_argument("--every", type=int, default=10)
    r.add_argument("--species", default="Na")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--no-relax", action="store_true")
    r.add_argument("--out", default="runs")
    r.set_defaults(fn=cmd_run)

    an = sub.add_parser("analyze", help="D, σ and Arrhenius fit for one run directory")
    an.add_argument("run_dir")
    an.set_defaults(fn=cmd_analyze)

    a = ap.parse_args(argv)
    # flush every line, so `nohup ... > log` shows progress while a run is going
    sys.stdout.reconfigure(line_buffering=True)
    a.fn(a)


if __name__ == "__main__":
    main()
