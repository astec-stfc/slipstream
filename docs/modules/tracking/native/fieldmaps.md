# `slipstream.tracking.native.fieldmaps`

[Source](../../../../src/slipstream/tracking/native/fieldmaps.py) · [Documentation index](../../../README.md)

## Physics

Field maps on uniform grids for the [injector](injector.md): axisymmetric `(r, z)` maps and Cartesian `(x, y, z)` maps, interpolated
linearly in each direction. Off the axis the field is the map's own, where [fields](fields.md) expands an on-axis profile to low order in
`r`.

A map is either a static magnetic field or an RF field. For a real RF map (a standing wave), `E = E_map cos(omega t + phase)` and
`B = B_map sin(omega t + phase)`, so near the axis `B_phi = -omega r E_z / (2 c^2)`. A 3D RF map can instead hold complex components (a
phasor map, as from CST): `E = Re[E_c exp(i (omega t + phase))]` and the same for `B`, which has the standing wave and the deflecting
modes of cavities with any phase between E and B.

### Limits and conventions

- Coordinates are metres, `E` is V/m and `B` is tesla, relative to each other. The amplitude is then set by the element: the peak of the
  on-axis `Ez` becomes `e_max_V_per_m` (for a deflecting map, the peak of its largest on-axis component of `E`, with no sign), the peak
  of the on-axis `Bz` becomes `b_max_T`, with its sign.
- An RF map whose on-axis `B` does not match its `E` is refused: that catches `H` in A/m, the other sign convention and a separately
  normalised `B`. For a 2D map `curl B = -(omega / c^2) E` must hold within 10 % of the peak. For a 3D map the same equation (for a
  phasor, `curl B = i (omega / c^2) E`, all three components) must hold as a fit along the axis, with a gain of 1 within 10 %: a field
  solver's own local error (15 % on a 1 mm mesh of the CLARA TDC) cancels in the fit, a wrong sign or unit, or a phase error of more than about 6 degrees, does not. The check
  uses the `frequency_hz` given, so a frequency that is wrong by more than 10 % is refused too.
- **The field is zero outside the grid**, radially and longitudinally. Make the map cover the beam, or put an aperture inside it.
- A map that stops where its field has not decayed has a step there. A particle that reaches the step within rounding of a time step can
  get one step more or less of the field, so in `float32` a few particles can differ visibly from `float64`. A 1D profile that stops at a
  non-zero value does the same.
- Static electric maps, travelling-wave grid maps and maps with a non-uniform grid are refused.
- A map must have a field on its axis to scale from (at least 1 % of its largest value): `Ez` or `Bz` for 2D maps and static maps,
  the largest component of `E` for a 3D RF map. A map whose largest on-axis component of `E` is not `Ez` is a deflecting map: it has no crest, so
  `auto_phase` takes `crest_deg` as set (0 if not) and ignores any `Ez` the map also has, and `phase_deg` is the phase of the phasor.
- A 2D map starts at `r = 0`. A 3D map has either a node on the line `x = y = 0` or the axis midway between two nodes (an even number of
  nodes, as CST writes a symmetric mesh); the axis is not on the edge of the grid.
- Solenoid maps take the `Solenoid` offsets and rotations. Cavity maps cannot be placed.
- The canonical emittances (`emit_can_*`) use the paraxial potential from the map's on-axis `Bz`, as for 1D solenoids.
- `track_differentiable` has gradients for the amplitude of a map and the phase of a cavity map. A placed solenoid has no knobs.
- ASTRA 3D field files and GDF files are not read. Convert them to the HDF5 layout below; `examples/xD_fieldmaps/gdf_to_hdf5.py` does it for GPT 2D maps
  and for the 3D complex E and H maps of CST.

## Usage

Name an HDF5 file (`.hdf5` or `.h5`) as the `file` of a `Cavity` or `Solenoid`. It has a `type` attribute and one flat dataset per coordinate and component,
one value per grid point, in any order. This is the LAURA layout, read here without LAURA installed.

| `type` | Datasets |
| --- | --- |
| `2DMagnetoStatic` | `r`, `z`, `Br`, `Bz` |
| `2DElectroDynamic` | `r`, `z`, `Er`, `Ez`, `Bphi` (or `Br`, LAURA's name for it) |
| `3DMagnetoStatic` | `x`, `y`, `z`, `Bx`, `By`, `Bz` |
| `3DElectroDynamic` | `x`, `y`, `z`, `Ex`, `Ey`, `Ez`, `Bx`, `By`, `Bz`; or the phasor form `ExRe`, `ExIm`, ... `BzRe`, `BzIm` (all twelve) |

GPT 2D maps convert with [`examples/xD_fieldmaps/gdf_to_hdf5.py`](../../../../examples/xD_fieldmaps/gdf_to_hdf5.py) (needs `easygdf`):
a solenoid map with columns `R`, `Z`, `Br`, `Bz`, and an RF map with columns `R`, `Z`, `Er`, `Ez`, `H` as GPT's `map25D_TM` reads them.
GPT applies `-sin(omega t + phi)` to its `H` column (the azimuthal B in tesla), the injector applies `+sin` to `Bphi`, so the script writes
`Bphi = -H`. A file with the wrong sign is refused when it is read, by the check of B against E on the axis.

The GPT phase `phi` of `map25D_TM` is the `phase_rad` of the map: `Cavity(..., phase_deg=phi_deg + 90, crest_deg=-90)` with
`absolute_phases=True`. With `e_max_V_per_m` set to the map's own signed on-axis peak of `Ez`, and `b_max_T` to its own signed on-axis peak of `Bz` times
GPT's factor, the field is GPT's.

For the 3D complex maps of GPT (`map3D_Ecomplex` and `map3D_Hcomplex`, which give `E = cos(omega t + phi) E_re - sin(omega t + phi) E_im`, the same
phasor) `gdf_to_hdf5.py rf3d E.gdf H.gdf out.hdf5` writes `B = mu0 H`, and the phase is the same: `Cavity(..., phase_deg=phi_deg, crest_deg=0)`
with `absolute_phases=True`. With `e_max_V_per_m` set to GPT's factor times the map's own on-axis peak of its largest component of `E`, the
field is GPT's. The script has two options for data that arrives damaged: `--cell-centres STEP` rebuilds coordinates that were written
rounded to three significant digits (the CLARA racetrack gun's), and `--rotate-b DEGREES` turns `B` by a constant angle when the check above
reports a gain with a phase (that gun's `H` is 9.2 degrees out of phase with its `E`, with a gain of 0.98, which could be a frequency or an `H` scale 2 %
from the one assumed). Check that the two are what the data's author knows before using them.

Importing through LAURA additionally needs a `units` attribute on every dataset, and a `length` attribute on a `2DElectroDynamic` file.
Arrays can be passed to `FieldMap2D` or `FieldMap3D` directly; the objects return `(Ex, Ey, Ez, Bx, By, Bz)` when called with
`(x, y, z, t)` tensors.

### API reference

```python
class FieldMap2D(GridFieldMap):
    def __init__(self, r, z, *, Er=None, Ez=None, Br=None, Bphi=None, Bz=None, e_max_V_per_m=None, b_max_T=None, frequency_hz=0.0, phase_rad=0.0, z_offset=0.0, device=None, dtype=None): ...
class FieldMap3D(GridFieldMap):
    def __init__(self, x, y, z, *, Ex=None, Ey=None, Ez=None, Bx=None, By=None, Bz=None, e_max_V_per_m=None, b_max_T=None, frequency_hz=0.0, phase_rad=0.0, z_offset=0.0, device=None, dtype=None): ...  # complex arrays give a phasor map
def grid_field(x, y, z, place, payload, e_factor, b_factor): ...
def field_map_from_hdf5(path: str | Path, *, e_max_V_per_m=None, b_max_T=None, frequency_hz=0.0, **kwargs) -> GridFieldMap: ...
```

## Numerical and implementation notes

### Accuracy

- Linear interpolation is second order: the error is about `h^2 F'' / 8` for spacing `h`. Against the exact field of a 5 cm current loop it
  is 8e-4 of the peak at `dr = 1 mm`, `dz = 2 mm`, and falls about fourfold when both halve.
- On a real gun-solenoid map (2D Poisson solution, 1 mm grid) 5 MeV electrons starting 0.5 to 30 mm off axis agree with GPT reading the
  same map within 0.2 µm after 0.4 m, once both are taken to zero time step. At the 0.25 ps step used, the first-order time-step error of
  the injector push was up to 25 µm. The paraxial expansion of that solenoid's own on-axis profile differs from GPT by 53 µm at 5 mm and
  6.6 mm at 30 mm.
- RF, on the CLARA 2.5-cell gun (Superfish, 0.25 mm grid, 96.6 MV/m on axis, 2998 MHz) and the main-solenoid map: 42 electrons from rest on
  the cathode, out to 3 mm radius, no space charge, against GPT reading the same two maps, at three RF phases. Once both are taken to zero
  time step the largest difference over the particles is 0.08 to 0.19 µm in position and 1e-5 in transverse `gamma beta` at the gun exit
  (0.17 m), and 0.23 to 0.72 µm at 1.19 m. That is inside GPT's own tolerance: its `accuracy(6)` and `accuracy(8)` differ (checked at two of the
  phases) by 0.1 to 0.2 µm at the exit and 1 to 3.5 µm at 1.19 m. At the 0.25 ps step the first-order time-step error of the injector push was 2 to 7 µm at the exit and
  27 to 44 µm at 1.19 m. The 1D model of the same gun and solenoid (on-axis profiles with their paraxial expansion) differs from GPT by
  0.7 to 5 µm at the exit and 22 to 66 µm at 1.19 m.

- 3D RF maps against GPT (`map3D_Ecomplex` and `map3D_Hcomplex`, no space charge), 31 electrons, out to 3.5 mm radius in the TDC and 2 mm in the gun (`float64`, once both are
  taken to zero time step). The CLARA transverse-deflecting cavity (CST, 1 mm grid, 2998.5 MHz, `E` real and `H` imaginary), 35 MeV, at 1 MV/m
  and at 3 MV/m, three RF phases, mean deflection up to 25 mm at 1 m: the largest difference is 0.002 to 0.025 µm in position, 4e-6 in
  transverse `gamma beta` and 1e-2 fs in arrival time, where GPT's `accuracy(6)` and `accuracy(8)` differ by 0.04 to 0.27 µm. A racetrack
  gun (CST, 0.25 mm grid, 2998 MHz assumed, 100 MV/m on axis, electrons from rest on the cathode, two phases, screens at 0.05 m and
  0.2 m): the largest difference over the particles that stay inside the map is 0.002 to 0.011 µm (GPT's own 0.016 to 0.084 µm). The map
  is 6.75 mm wide, so with the gun's transverse fields up to half of the particles had left it by 0.2 m, and for those the cut-off at the
  edge of the grid is where the two codes differ (up to 8 µm), as in the note on stepped fields above. At the 1 ps step the first-order
  time-step error of the injector push was up to 0.1 µm for the TDC, and at 0.05 ps up to 34 µm for the gun.

### Cost and paths

Maps are entries of the injector's element list, evaluated by the same PyTorch field kernel on the eager, compiled, Warp-push and
differentiable paths. A map solenoid or cavity does not use the Warp field kernels (nor do the 1D elements: the injector's step evaluates
its fields in compiled PyTorch).
