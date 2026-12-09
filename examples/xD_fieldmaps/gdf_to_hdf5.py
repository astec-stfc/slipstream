"""Convert GPT (GDF) field maps to the HDF5 files the injector reads (docs/modules/tracking/native/fieldmaps.md).

    python gdf_to_hdf5.py solenoid map.gdf out.hdf5      # 2D, columns R Z Br Bz, in metres and tesla
    python gdf_to_hdf5.py rf map.gdf out.hdf5            # 2D, columns R Z Er Ez H, as GPT's map25D_TM reads them
    python gdf_to_hdf5.py rf3d E.gdf H.gdf out.hdf5      # 3D, columns x y z and ExRe ... EzIm, HxRe ... HzIm, as GPT's
                                                         # map3D_Ecomplex and map3D_Hcomplex read them

Needs ``easygdf`` and ``h5py``. For the 2D kinds the column names can be changed with --columns, for example
``--columns r z br bz``.

GPT's ``map25D_TM`` applies ``-sin(omega t + phi)`` to the ``H`` column, which is the azimuthal B field in tesla. The injector
applies ``+sin`` to ``Bphi``, so ``Bphi = -H``. A map with the wrong sign is refused when it is read.

``map3D_Ecomplex`` and ``map3D_Hcomplex`` take ``E = Re[E_c exp(i (omega t + phi))]`` and ``B = mu0 Re[H_c exp(i (omega t + phi))]``,
the injector's convention for a complex map, so ``B = mu0 H`` and the same phase ``phi`` is the ``phase_rad`` of the map.

Some 3D maps (CST exports) were written with 3 significant digits in the coordinates: at z = 0.1 m the nodes of a 0.25 mm mesh
then repeat. ``--cell-centres STEP`` rebuilds x, y and z as the cell centres (k + 1/2) STEP of a mesh with this step, z from the
order of the points (z must change fastest, upwards), and stops if the result does not round to the file's own coordinates.

An E and an H map exported with different global phases fail the injector's check of B against E. The error message gives the gain
of curl B on i omega E / c^2, a complex number whose phase is that offset; ``--rotate-b DEGREES`` multiplies B by exp(i DEGREES) to
undo it (for a gain of 0.965 - 0.157i, the phase is -9.2 degrees, so ``--rotate-b 9.2``).
"""
import argparse
import math

import easygdf
import h5py
import numpy as np

MU0 = 4e-7 * math.pi
KINDS = {  # kind: (HDF5 type, GDF column names, HDF5 dataset names, sign of each column)
    "solenoid": ("2DMagnetoStatic", ("R", "Z", "Br", "Bz"), ("r", "z", "Br", "Bz"), (1, 1, 1, 1)),
    "rf": ("2DElectroDynamic", ("R", "Z", "Er", "Ez", "H"), ("r", "z", "Er", "Ez", "Bphi"), (1, 1, 1, 1, -1)),
}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("kind", choices=[*KINDS, "rf3d"])
parser.add_argument("files", nargs="+", help="the GDF file (E and H files for rf3d), then the HDF5 file to write")
parser.add_argument("--columns", nargs="+", help="the GDF column names of a 2D kind, in the order shown above")
parser.add_argument("--cell-centres", type=float, metavar="STEP", help="rf3d: rebuild rounded coordinates, see above")
parser.add_argument("--rotate-b", type=float, default=0.0, metavar="DEGREES", help="rf3d: multiply B by exp(i DEGREES), see above")
args = parser.parse_args()
*sources, target = args.files
if len(sources) != (2 if args.kind == "rf3d" else 1):
    parser.error(f"{args.kind} takes {'E and H files' if args.kind == 'rf3d' else 'one GDF file'} and the file to write")


def load(path):
    return {b["name"]: np.asarray(b["value"]) for b in easygdf.load(path)["blocks"]}


if args.kind == "rf3d":
    e, h_field = load(sources[0]), load(sources[1])
    if any(not np.array_equal(e[a], h_field[a]) for a in "xyz"):
        parser.error("the E and H maps must list the same points in the same order")
    coords = {a: e[a] for a in "xyz"}
    if args.cell_centres:
        step, nx, ny = args.cell_centres, len(np.unique(e["x"])), len(np.unique(e["y"]))
        per_line = len(e["z"]) // (nx * ny)
        z_lines = e["z"].reshape(-1, per_line)
        if len(e["z"]) != nx * ny * per_line or (np.diff(z_lines, axis=1) < 0).any() or (np.ptp(e["x"].reshape(-1, per_line), axis=1)).any():
            parser.error("--cell-centres needs the points in x, y, z order with z changing fastest, upwards")
        rebuilt = {"x": (np.round(e["x"] / step - 0.5) + 0.5) * step, "y": (np.round(e["y"] / step - 0.5) + 0.5) * step,
                   "z": np.tile((np.arange(per_line) + 0.5) * step, nx * ny)}
        for a in "xyz":  # the file's value must be the rebuilt one rounded to 3 significant digits
            if (np.abs(rebuilt[a] - coords[a]) > 5.1e-3 * np.abs(rebuilt[a]) + 1e-12).any():
                parser.error(f"{a} does not round to the file's values: the mesh step or the order is not as given")
        coords = rebuilt
    with h5py.File(target, "w") as h:
        h.attrs["type"] = "3DElectroDynamic"
        for a in "xyz":
            h.create_dataset(a, data=coords[a])
        turn = np.exp(1j * math.radians(args.rotate_b))
        for a in "xyz":
            b = MU0 * (h_field[f"H{a}Re"] + 1j * h_field[f"H{a}Im"]) * turn
            for part, values in (("Re", b.real), ("Im", b.imag)):
                h.create_dataset(f"E{a}{part}", data=e[f"E{a}{part}"])
                h.create_dataset(f"B{a}{part}", data=values)
    print(f"{target}: 3DElectroDynamic, {len(e['x'])} points")
else:
    kind, defaults, names, signs = KINDS[args.kind]
    columns = args.columns or defaults
    if len(columns) != len(names):
        parser.error(f"{args.kind} needs {len(names)} column names, got {len(columns)}")
    blocks = load(sources[0])
    with h5py.File(target, "w") as h:
        h.attrs["type"] = kind
        for name, column, sign in zip(names, columns, signs):
            h.create_dataset(name, data=sign * blocks[column])
    print(f"{target}: {kind}, {len(blocks[columns[0]])} points")
