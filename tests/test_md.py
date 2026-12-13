import warnings

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT

from na_ionbench import analysis
from na_ionbench.md import MDSettings, run_md


def test_run_md_keeps_centre_of_mass_fixed(tmp_path):
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)  # 32 atoms, cheap EMT
    s = MDSettings(temperature_K=600, timestep_fs=2.0, equil_steps=20, prod_steps=200,
                   sample_every=10, seed=1)
    with warnings.catch_warnings():
        # the deprecated Langevin fixcm=True path must not be used
        warnings.filterwarnings("error", message=".*fixcm.*", category=FutureWarning)
        path = run_md(atoms, EMT(), s, tmp_path, species="Cu")

    pos, dt_fs, volume, meta = analysis.load_run(path)
    assert pos.shape == (s.prod_steps // s.sample_every, len(atoms), 3)
    assert dt_fs == s.timestep_fs * s.sample_every
    assert volume == np.float64(atoms.get_volume())
    assert meta["n_species"] == len(atoms)
    # all atoms are Cu, so the stored positions give the full centre of mass
    com_drift = np.abs(pos.mean(axis=1) - pos[0].mean(axis=0)).max()
    assert com_drift < 1e-6
    # atoms really moved (the constraint does not freeze them)
    assert np.abs(pos[-1] - pos[0]).max() > 0.01
