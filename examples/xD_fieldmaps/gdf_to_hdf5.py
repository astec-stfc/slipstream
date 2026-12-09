"""Convert GPT (GDF) 2D field maps to the HDF5 files the injector reads (docs/modules/tracking/native/fieldmaps.md).

    python gdf_to_hdf5.py solenoid map.gdf out.hdf5      # columns R Z Br Bz, in metres and tesla
    python gdf_to_hdf5.py rf map.gdf out.hdf5            # columns R Z Er Ez H, as GPT's map25D_TM reads them

Needs ``easygdf`` and ``h5py``. Column names can be changed with --columns, for example ``--columns r z br bz``.

GPT's ``map25D_TM`` applies ``-sin(omega t + phi)`` to the ``H`` column, which is the azimuthal B field in tesla. The injector
applies ``+sin`` to ``Bphi``, so ``Bphi = -H``. A map with the wrong sign is refused when it is read.
"""
import argparse

import easygdf
import h5py
import numpy as np

KINDS = {  # kind: (HDF5 type, GDF column names, HDF5 dataset names, sign of each column)
    "solenoid": ("2DMagnetoStatic", ("R", "Z", "Br", "Bz"), ("r", "z", "Br", "Bz"), (1, 1, 1, 1)),
    "rf": ("2DElectroDynamic", ("R", "Z", "Er", "Ez", "H"), ("r", "z", "Er", "Ez", "Bphi"), (1, 1, 1, 1, -1)),
}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("kind", choices=KINDS)
parser.add_argument("gdf")
parser.add_argument("hdf5")
parser.add_argument("--columns", nargs="+", help="the GDF column names, in the order shown above")
args = parser.parse_args()

kind, defaults, names, signs = KINDS[args.kind]
columns = args.columns or defaults
if len(columns) != len(names):
    parser.error(f"{args.kind} needs {len(names)} column names, got {len(columns)}")
blocks = {b["name"]: np.asarray(b["value"]) for b in easygdf.load(args.gdf)["blocks"]}
with h5py.File(args.hdf5, "w") as h:
    h.attrs["type"] = kind
    for name, column, sign in zip(names, columns, signs):
        h.create_dataset(name, data=sign * blocks[column])
print(f"{args.hdf5}: {kind}, {len(blocks[columns[0]])} points")
