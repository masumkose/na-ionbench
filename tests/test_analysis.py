import numpy as np
import pytest

from na_ionbench import analysis


def random_walk(D_cm2_s, n_atoms=64, n_frames=4000, dt_fs=10.0, seed=0):
    """3D Gaussian walk whose true diffusion coefficient is D."""
    D_A2_fs = D_cm2_s * 10.0  # cm²/s -> Å²/fs
    sigma = np.sqrt(2 * D_A2_fs * dt_fs)
    steps = np.random.default_rng(seed).normal(0.0, sigma, size=(n_frames, n_atoms, 3))
    return np.cumsum(steps, axis=0)


@pytest.mark.parametrize("D", [1e-6, 1e-5, 1e-4])
def test_recovers_known_diffusion(D):
    pos = random_walk(D)
    r = analysis.diffusion_from_positions(pos, dt_fs=10.0, temperature_K=600)
    assert r.D_cm2_s == pytest.approx(D, rel=0.15)
    # 40 ps is too short for D = 1e-6 cm²/s (MSD ~1 Å²): the run must be flagged
    assert r.converged == (D >= 1e-5)


def test_flags_vibrating_ions():
    rng = np.random.default_rng(1)
    pos = rng.normal(0, 0.1, size=(2000, 32, 3))  # rattling in place, no net motion
    r = analysis.diffusion_from_positions(pos, dt_fs=10.0, temperature_K=300)
    assert not r.converged
    assert "vibrate" in r.note


def test_arrhenius_recovers_activation_energy():
    Ea, D0 = 0.25, 1e-3
    temps = [500, 600, 700, 800]
    res = [analysis.DiffusionResult(T, D0 * np.exp(-Ea / (analysis.K_B_EV * T)), 0, 50, 100, True)
           for T in temps]
    fit = analysis.arrhenius(res)
    assert fit.Ea_eV == pytest.approx(Ea, rel=1e-6)
    assert fit.D_at(300) == pytest.approx(D0 * np.exp(-Ea / (analysis.K_B_EV * 300)), rel=1e-6)


def test_nernst_einstein_order_of_magnitude():
    # 8 Na in 500 Å^3 with D = 1e-6 cm²/s at 300 K -> about 0.1 S/cm
    s = analysis.nernst_einstein_S_cm(1e-6, 8, 500.0, 300.0)
    assert 0.05 < s < 0.2
