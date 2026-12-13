"""Uniform access to universal ML interatomic potentials.

Every model is loaded in float32 because Apple's MPS backend has no float64.
`device="auto"` tries MPS, then CUDA, then CPU, and falls back to CPU if the
model cannot run a single-point calculation on the chosen device.
"""
from __future__ import annotations

import warnings

import numpy as np
from ase import Atoms
from ase.build import bulk

MODELS = {
    "mace-mp-small": "MACE-MP-0 small (Materials Project, PBE)",
    "mace-mp-medium": "MACE-MP-0 medium (Materials Project, PBE)",
    "orb-v3": "Orb v3 conservative, inf neighbours, OMat24",
    "chgnet": "CHGNet 0.3 (Materials Project trajectories)",
}


def _pick_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load(name: str, device: str):
    if name.startswith("mace-mp-"):
        from mace.calculators import mace_mp

        size = name.split("-")[-1]
        return mace_mp(model=size, device=device, default_dtype="float32")
    if name == "orb-v3":
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.calculator import ORBCalculator

        orbff = pretrained.orb_v3_conservative_inf_omat(device=device, precision="float32-high")
        return ORBCalculator(orbff, device=device)
    if name == "chgnet":
        from chgnet.model.dynamics import CHGNetCalculator

        return CHGNetCalculator(use_device=device)
    raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(MODELS)}")


def _smoke_test(calc) -> None:
    atoms: Atoms = bulk("NaCl", "rocksalt", a=5.64)
    atoms.calc = calc
    e = atoms.get_potential_energy()
    if not np.isfinite(e):
        raise RuntimeError("non-finite energy")


def get_calculator(name: str, device: str = "auto"):
    """Return (calculator, device actually used)."""
    dev = _pick_device(device)
    try:
        calc = _load(name, dev)
        _smoke_test(calc)
        return calc, dev
    except Exception as exc:  # MPS kernels are missing for some ops
        if dev == "cpu":
            raise
        warnings.warn(f"{name} failed on {dev} ({exc!s:.120}); falling back to CPU")
        calc = _load(name, "cpu")
        _smoke_test(calc)
        return calc, "cpu"
