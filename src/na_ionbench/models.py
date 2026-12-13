"""Uniform access to universal ML interatomic potentials.

Every model is loaded in float32 because Apple's MPS backend has no float64.
`device="auto"` uses CUDA if available, otherwise CPU: on Apple Silicon the CPU
beat MPS for mace-mp-small up to 1000 atoms (results/2026-12-13_speed-benchmark.md).
MPS is used only when asked for explicitly. If the model cannot run a
single-point calculation on the chosen device, it falls back to CPU.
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

    # MPS is opt-in: slower than CPU for mace-mp-small on an M4 Max
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load(name: str, device: str):
    if name.startswith("mace-mp-"):
        from mace.calculators import mace_mp

        size = name.split("-")[-1]
        if device != "mps":
            return mace_mp(model=size, device=device, default_dtype="float32")
        # MACE-MP checkpoints are stored in float64, and torch.load(map_location="mps")
        # fails before MACE gets to cast them. Build on CPU in float32, then move.
        from mace.tools import torch_tools

        calc = mace_mp(model=size, device="cpu", default_dtype="float32")
        calc.models = [m.to("mps") for m in calc.models]
        calc.device = torch_tools.init_device("mps")
        return calc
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
