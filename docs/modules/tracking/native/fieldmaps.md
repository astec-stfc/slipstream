# `slipstream.tracking.native.fieldmaps`

[Source](../../../../src/slipstream/tracking/native/fieldmaps.py) · [Documentation index](../../../README.md)

## Physics

Field maps on uniform grids for the [injector](injector.md): axisymmetric `(r, z)` maps and Cartesian `(x, y, z)` maps, interpolated
linearly in each direction. Off the axis the field is the map's own, where [fields](fields.md) expands an on-axis profile to low order in
`r`.

A map is either a static magnetic field or a standing-wave RF field. For RF, `E = E_map cos(omega t + phase)` and
`B = B_map sin(omega t + phase)`, so near the axis `B_phi = -omega r E_z / (2 c^2)`.

### Limits and conventions

- Coordinates are metres, `E` is V/m and `B` is tesla, relative to each other. The amplitude is then set by the element: the peak of the
  on-axis `Ez` becomes `e_max_V_per_m`, the peak of the on-axis `Bz` becomes `b_max_T`, with its sign.
- An RF map whose on-axis `B` does not satisfy `curl B = -(omega / c^2) E` within 10 % of the peak is refused: that catches `H` in A/m,
  the other sign convention and a separately normalised `B`.
- **The field is zero outside the grid**, radially and longitudinally. Make the map cover the beam, or put an aperture inside it.
- A map that stops where its field has not decayed has a step there. A particle that reaches the step within rounding of a time step can
  get one step more or less of the field, so in `float32` a few particles can differ visibly from `float64`. A 1D profile that stops at a
  non-zero value does the same.
- Static electric maps, travelling-wave grid maps and maps with a non-uniform grid are refused.
- A map must have a longitudinal field on its axis to scale from (at least 1 % of its largest value), so deflecting-cavity and multipole
  maps are not covered.
- A 2D map starts at `r = 0`. A 3D map has grid nodes on the line `x = y = 0`, away from the edge of the grid.
- Solenoid maps take the `Solenoid` offsets and rotations. Cavity maps cannot be placed.
- The canonical emittances (`emit_can_*`) use the paraxial potential from the map's on-axis `Bz`, as for 1D solenoids.
- `track_differentiable` has gradients for the amplitude of a map and the phase of a cavity map. A placed solenoid has no knobs.
- ASTRA 3D field files and GDF files are not read. Convert them to the HDF5 layout below.

## Usage

Name an HDF5 file (`.hdf5` or `.h5`) as the `file` of a `Cavity` or `Solenoid`. It has a `type` attribute and one flat dataset per coordinate and component,
one value per grid point, in any order. This is the LAURA layout, read here without LAURA installed.

| `type` | Datasets |
| --- | --- |
| `2DMagnetoStatic` | `r`, `z`, `Br`, `Bz` |
| `2DElectroDynamic` | `r`, `z`, `Er`, `Ez`, `Bphi` (or `Br`, LAURA's name for it) |
| `3DMagnetoStatic` | `x`, `y`, `z`, `Bx`, `By`, `Bz` |
| `3DElectroDynamic` | `x`, `y`, `z`, `Ex`, `Ey`, `Ez`, `Bx`, `By`, `Bz` |

A GPT 2D solenoid map (columns `R`, `Z`, `Br`, `Bz`) converts with `easygdf`:

```python
import easygdf, h5py

blocks = {b["name"]: b["value"] for b in easygdf.load("solenoid.gdf")["blocks"]}
with h5py.File("solenoid.hdf5", "w") as h:
    h.attrs["type"] = "2DMagnetoStatic"
    for name, column in (("r", "R"), ("z", "Z"), ("Br", "Br"), ("Bz", "Bz")):
        h[name] = blocks[column]
```

Importing through LAURA additionally needs a `units` attribute on every dataset, and a `length` attribute on a `2DElectroDynamic` file.
Arrays can be passed to `FieldMap2D` or `FieldMap3D` directly; the objects return `(Ex, Ey, Ez, Bx, By, Bz)` when called with
`(x, y, z, t)` tensors.

### API reference

```python
class FieldMap2D(GridFieldMap):
    def __init__(self, r, z, *, Er=None, Ez=None, Br=None, Bphi=None, Bz=None, e_max_V_per_m=None, b_max_T=None, frequency_hz=0.0, phase_rad=0.0, z_offset=0.0, device=None, dtype=None): ...
class FieldMap3D(GridFieldMap):
    def __init__(self, x, y, z, *, Ex=None, Ey=None, Ez=None, Bx=None, By=None, Bz=None, e_max_V_per_m=None, b_max_T=None, frequency_hz=0.0, phase_rad=0.0, z_offset=0.0, device=None, dtype=None): ...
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

### Cost and paths

Maps are entries of the injector's element list, evaluated by the same PyTorch field kernel on the eager, compiled, Warp-push and
differentiable paths. A map solenoid or cavity does not use the Warp field kernels (nor do the 1D elements: the injector's step evaluates
its fields in compiled PyTorch).
