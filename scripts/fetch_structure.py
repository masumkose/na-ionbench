"""Download the most stable Materials Project structure for a formula.

Usage:  export MP_API_KEY=...   (free key: https://next-gen.materialsproject.org/api)
        python scripts/fetch_structure.py Na2B12H12
Writes structures/<formula>_<mp-id>.cif and prints the candidates it saw.
"""
import os
import sys
from pathlib import Path

from mp_api.client import MPRester


def main() -> None:
    formula = sys.argv[1]
    key = os.environ.get("MP_API_KEY")
    if not key:
        sys.exit("Set MP_API_KEY first (free at https://next-gen.materialsproject.org/api)")
    with MPRester(key) as mpr:
        docs = mpr.materials.summary.search(formula=formula,
                                            fields=["material_id", "energy_above_hull", "nsites", "structure"])
    if not docs:
        sys.exit(f"No Materials Project entry for {formula}; use a CIF from the literature (ICSD/COD)")
    docs.sort(key=lambda d: d.energy_above_hull)
    for d in docs:
        print(f"{d.material_id}  E_hull={d.energy_above_hull:.3f} eV/atom  {d.nsites} atoms")
    best = docs[0]
    out = Path("structures")
    out.mkdir(exist_ok=True)
    path = out / f"{formula}_{best.material_id}.cif"
    best.structure.to(filename=str(path))
    print("saved", path)


if __name__ == "__main__":
    main()
