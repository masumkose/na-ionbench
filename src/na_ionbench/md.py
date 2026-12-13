"""Relaxation and NVT molecular dynamics with convergence-friendly defaults."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.constraints import FixCom
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.optimize import FIRE


@dataclass
class MDSettings:
    temperature_K: float
    timestep_fs: float = 1.0
    equil_steps: int = 2_000
    prod_steps: int = 20_000
    sample_every: int = 10
    friction_per_fs: float = 0.01
    seed: int = 0


def load_structure(path: str | Path, supercell: tuple[int, int, int] = (1, 1, 1)) -> Atoms:
    atoms = read(path)
    if supercell != (1, 1, 1):
        atoms = atoms.repeat(supercell)
    return atoms


def relax(atoms: Atoms, calc, fmax: float = 0.02, steps: int = 500) -> Atoms:
    atoms = atoms.copy()
    atoms.calc = calc
    FIRE(FrechetCellFilter(atoms), logfile=None).run(fmax=fmax, steps=steps)
    return atoms


def run_md(atoms: Atoms, calc, s: MDSettings, out_dir: str | Path, species: str = "Na") -> Path:
    """Run equilibration + production; store unwrapped positions of `species`.

    Writes `<out_dir>/T<temp>K.npz` with positions (frames, n, 3) in Å, the
    sampling interval in fs, cell volume in Å^3 and run metadata.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    atoms = atoms.copy()
    atoms.calc = calc
    # Keep the centre of mass fixed with a constraint rather than Langevin's
    # deprecated fixcm=True, which does not sample NVT exactly in small cells.
    atoms.set_constraint(FixCom())
    rng = np.random.default_rng(s.seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=s.temperature_K, rng=rng)
    Stationary(atoms)
    dyn = Langevin(atoms, s.timestep_fs * units.fs, temperature_K=s.temperature_K,
                   friction=s.friction_per_fs / units.fs, fixcm=False, rng=rng)

    t0 = time.time()
    dyn.run(s.equil_steps)

    idx = np.array([i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == species])
    if idx.size == 0:
        raise ValueError(f"no {species} atoms in structure")
    frames: list[np.ndarray] = []
    # ASE keeps positions unwrapped during MD unless something wraps them explicitly.
    dyn.attach(lambda: frames.append(atoms.positions[idx].copy()), interval=s.sample_every)

    t_prod = time.time()
    every = max(1, s.prod_steps // 10)

    def report() -> None:
        done = dyn.nsteps - s.equil_steps
        if done <= 0:
            return
        rate = done / (time.time() - t_prod)
        print(f"  T={s.temperature_K:.0f} K  {done}/{s.prod_steps} steps  {rate:.1f} steps/s  "
              f"~{(s.prod_steps - done) / rate / 60:.0f} min left", flush=True)

    dyn.attach(report, interval=every)
    dyn.run(s.prod_steps)
    wall = time.time() - t0

    path = out / f"T{int(round(s.temperature_K))}K.npz"
    meta = {**asdict(s), "species": species, "n_atoms": len(atoms), "n_species": int(idx.size),
            "wall_seconds": wall, "steps_per_second": (s.equil_steps + s.prod_steps) / wall}
    np.savez_compressed(path, positions=np.asarray(frames), dt_fs=s.timestep_fs * s.sample_every,
                        volume_A3=atoms.get_volume(), meta=json.dumps(meta))
    write(out / f"T{int(round(s.temperature_K))}K_final.extxyz", atoms)
    return path
