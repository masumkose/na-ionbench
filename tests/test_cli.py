import json

import numpy as np
import pytest

from na_ionbench import cli


def write_run(path, positions, dt_fs, temperature_K, volume_A3=500.0):
    meta = {"temperature_K": temperature_K, "n_species": positions.shape[1]}
    np.savez_compressed(path, positions=positions, dt_fs=dt_fs, volume_A3=volume_A3,
                        meta=json.dumps(meta))


def test_analyze_empty_dir_exits_cleanly(tmp_path):
    with pytest.raises(SystemExit, match="no T<temp>K.npz"):
        cli.main(["analyze", str(tmp_path)])


def test_analyze_writes_strict_json(tmp_path):
    rng = np.random.default_rng(0)
    # one carrier -> one block -> NaN error estimate; vibrating -> unconverged
    write_run(tmp_path / "T500K.npz", rng.normal(0, 0.1, size=(500, 1, 3)), 10.0, 500.0)
    cli.main(["analyze", str(tmp_path)])
    text = (tmp_path / "summary.json").read_text()
    assert "NaN" not in text
    run = json.loads(text)["runs"][0]
    assert run["D_err_cm2_s"] is None
    assert run["converged"] is False
    assert run["sigma_S_cm"] is None  # no σ from unconverged runs


def test_analyze_converged_runs_and_arrhenius_json(tmp_path):
    rng = np.random.default_rng(1)
    for T in (500.0, 600.0, 700.0):
        # random walk of 8 carriers; step grows with T so the fit has a positive Ea
        step = 0.3 * np.exp(-0.5 * 1000.0 / T)
        pos = np.cumsum(rng.normal(0, step, size=(1000, 8, 3)), axis=0)
        write_run(tmp_path / f"T{T:.0f}K.npz", pos, 10.0, T)
    cli.main(["analyze", str(tmp_path)])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert all(r["converged"] is True for r in summary["runs"])
    assert all(r["sigma_S_cm"] > 0 for r in summary["runs"])
    assert summary["arrhenius"]["Ea_eV"] > 0
