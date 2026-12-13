"""Measure MD speed (steps/s) per model, device and cell size on this machine.

Usage:  python scripts/benchmark_speed.py --models mace-mp-small chgnet orb-v3 --devices cpu mps
Writes benchmarks/speed_<hostname>.csv. Run once in week 1; the 12-week plan
is sized from these numbers.
"""
from __future__ import annotations

import argparse
import csv
import platform
import socket
import time
import warnings
from pathlib import Path

from ase import units
from ase.build import bulk
from ase.constraints import FixCom
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from na_ionbench.models import get_calculator


def cell_with_n_atoms(n_target: int):
    base = bulk("NaCl", "rocksalt", a=5.64, cubic=True)  # 8 atoms
    k = max(1, round((n_target / len(base)) ** (1 / 3)))
    return base.repeat((k, k, k))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mace-mp-small"])
    ap.add_argument("--devices", nargs="+", default=["cpu", "mps"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[64, 216, 512, 1000])
    ap.add_argument("--steps", type=int, default=50)
    a = ap.parse_args()

    out = Path("benchmarks")
    out.mkdir(exist_ok=True)
    path = out / f"speed_{socket.gethostname().split('.')[0]}.csv"
    rows = []
    for model in a.models:
        for dev in a.devices:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    calc, used = get_calculator(model, dev)
                except Exception as e:
                    print(f"{model:15s} {dev:4s} unavailable: {e!s:.100}")
                    continue
            if used != dev:
                print(f"{model:15s} {dev:4s} fell back to {used}; skipping duplicate")
                continue
            for n in a.sizes:
                atoms = cell_with_n_atoms(n)
                atoms.calc = calc
                atoms.set_constraint(FixCom())  # same thermostat setup as md.run_md
                MaxwellBoltzmannDistribution(atoms, temperature_K=600)
                dyn = Langevin(atoms, 1.0 * units.fs, temperature_K=600, friction=0.01 / units.fs,
                               fixcm=False)
                dyn.run(5)  # warm-up / compilation
                t = time.time()
                dyn.run(a.steps)
                sps = a.steps / (time.time() - t)
                ps_per_hour = sps * 3600 / 1000
                rows.append(dict(model=model, device=dev, atoms=len(atoms), steps_per_s=round(sps, 2),
                                 ps_per_hour_at_1fs=round(ps_per_hour, 1), machine=platform.machine()))
                print(f"{model:15s} {dev:4s} {len(atoms):5d} atoms  {sps:7.2f} steps/s  "
                      f"{ps_per_hour:7.1f} ps/h")
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["model"])
        wr.writeheader()
        wr.writerows(rows)
    print("saved", path)


if __name__ == "__main__":
    main()
