"""Diffusion, Arrhenius and Nernst–Einstein conductivity from MD trajectories.

The built-in estimator fits MSD(t) = 6 D t over the middle of the time range
and reports a block-averaged standard error. For publication-grade error bars,
`kinisi_diffusion` uses the Bayesian estimator from the kinisi package.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import constants as C

E_CHARGE = C.e
K_B = C.k
K_B_EV = C.k / C.e


@dataclass
class DiffusionResult:
    temperature_K: float
    D_cm2_s: float
    D_err_cm2_s: float
    msd_final_A2: float
    duration_ps: float
    converged: bool
    note: str = ""


def msd(positions: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Time-averaged mean squared displacement (Å²) for lags 0..max_lag-1."""
    n = positions.shape[0]
    max_lag = max_lag or n // 2
    out = np.empty(max_lag)
    out[0] = 0.0
    for lag in range(1, max_lag):
        d = positions[lag:] - positions[:-lag]
        out[lag] = np.mean(np.sum(d * d, axis=-1))
    return out


def diffusion_from_positions(positions: np.ndarray, dt_fs: float, temperature_K: float,
                             n_blocks: int = 5, min_msd_A2: float = 5.0) -> DiffusionResult:
    lag_max = positions.shape[0] // 2
    t_fs = np.arange(lag_max) * dt_fs
    lo, hi = int(0.1 * lag_max), lag_max
    curve = msd(positions, lag_max)
    slope = np.polyfit(t_fs[lo:hi], curve[lo:hi], 1)[0]  # Å²/fs
    D = slope / 6.0 * 1e-16 / 1e-15  # Å²/fs -> cm²/s

    # block average over atoms for an error estimate
    blocks = np.array_split(np.arange(positions.shape[1]), min(n_blocks, positions.shape[1]))
    Ds = []
    for b in blocks:
        c = msd(positions[:, b], lag_max)
        Ds.append(np.polyfit(t_fs[lo:hi], c[lo:hi], 1)[0] / 6.0 * 0.1)
    err = float(np.std(Ds, ddof=1) / np.sqrt(len(Ds))) if len(Ds) > 1 else float("nan")

    final = float(curve[-1])
    converged = bool(final >= min_msd_A2 and D > 0)
    note = "" if converged else f"MSD {final:.1f} Å² < {min_msd_A2} Å²: ions mostly vibrate; run longer or hotter"
    return DiffusionResult(temperature_K, float(D), err, final,
                           positions.shape[0] * dt_fs / 1000.0, converged, note)


def load_run(path: str | Path) -> tuple[np.ndarray, float, float, dict]:
    z = np.load(path, allow_pickle=False)
    return z["positions"], float(z["dt_fs"]), float(z["volume_A3"]), json.loads(str(z["meta"]))


def nernst_einstein_S_cm(D_cm2_s: float, n_carriers: int, volume_A3: float, temperature_K: float,
                         charge: int = 1, haven_ratio: float = 1.0) -> float:
    """σ = n q² D / (H_R k_B T), returned in S/cm."""
    n_per_cm3 = n_carriers / (volume_A3 * 1e-24)
    return n_per_cm3 * (charge * E_CHARGE) ** 2 * D_cm2_s / (haven_ratio * K_B * temperature_K)


@dataclass
class ArrheniusFit:
    Ea_eV: float
    Ea_err_eV: float
    D0_cm2_s: float

    def D_at(self, temperature_K: float) -> float:
        return self.D0_cm2_s * np.exp(-self.Ea_eV / (K_B_EV * temperature_K))


def arrhenius(results: list[DiffusionResult]) -> ArrheniusFit:
    ok = [r for r in results if r.converged]
    if len(ok) < 3:
        raise ValueError(f"need ≥3 converged temperatures for an Arrhenius fit, have {len(ok)}")
    x = 1.0 / np.array([r.temperature_K for r in ok])
    y = np.log([r.D_cm2_s for r in ok])
    (m, b), cov = np.polyfit(x, y, 1, cov=True)
    return ArrheniusFit(Ea_eV=float(-m * K_B_EV), Ea_err_eV=float(np.sqrt(cov[0, 0]) * K_B_EV),
                        D0_cm2_s=float(np.exp(b)))


def kinisi_diffusion(npz_path: str | Path):  # pragma: no cover - optional dependency
    """Bayesian D with credible interval via kinisi (pip install kinisi)."""
    raise NotImplementedError("kinisi integration is planned for week 3; use diffusion_from_positions for now")
