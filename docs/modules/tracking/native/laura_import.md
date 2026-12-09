# `slipstream.tracking.native.laura_import`

[Source](../../../../src/slipstream/tracking/native/laura_import.py) · [Documentation index](../../../README.md)

## Physics

Maps LAURA section records into the native element specification used for linac transport. Magnetic/RF parameters and optional structure wakes retain the same physical interpretation as the lattice importer.

### CSR bends

A bend gets `csr=True` when its LAURA `simulation.csr_enable` is on, which is the LAURA default and the rule LAURA's elegant export uses to
write `CSRCSBEND`. `csr_bends=[names]` replaces that rule with exactly the named bends (case-insensitive, `()` for none); a name that is not a
bend of the section raises `ValueError`. The drifts after a CSR bend carry its wake, as in `parse_elegant_lattice`. No CSR is applied unless
`LinacTracker(csr=True)` is also set.

### Limits and conventions

- Unsupported elements follow the current mapper's fallback rules; a drift is not a substitute for the original element's missing physics.
- A powered deflecting or crab cavity raises `NotImplementedError`; with zero amplitude it is a drift.
- A wake switched off in LAURA (`simulation.wakefield_enable=False`) is not loaded.
- `linac_twiss_table` is uncoupled: it raises `NotImplementedError` for a magnet rolled by other than a multiple of 90 degrees.
- Magnet offsets, pitch, yaw and bend roll errors are not imported (a warning names the magnet). The magnet's own roll (`tilt`) is.
- Bend `synch_rad`/`isr` stay off and the edge model stays `edge1_effects=edge2_effects=1`, whatever LAURA's elegant export writes.
- The linac import uses no field maps. 2D and 3D maps are tracked by `Injector` only ([fieldmaps](fieldmaps.md)).

## Usage

Use `parse_laura_lattice(machine_module, section_name, load_wakes=True, csr_bends=None)`. LAURA and its lattice packages are optional dependencies imported by this module.

### API reference

```python
def parse_laura_lattice(machine_module, section_name: str, load_wakes: bool=True, csr_bends: Iterable[str] | None=None) -> list[ElementSpec]: ...
```

### `parse_laura_lattice`

Real per-element linac list for `LinacTracker`, in beamline order --
the LAURA-sourced equivalent of `lattice_import.parse_elegant_lattice`.

Dispatch follows `parse_elegant_lattice`: quadrupole/sextupole/
dipole/RF-cavity keep their real physics, anything else with nonzero
length becomes a plain drift (correctors, apertures, diagnostics --
real elegant CLARA `.lte` files have no transport model for these
either), zero-length dropped. Same 1-based `occurrence` counters, for
the same downstream reason (error-matching identity, see `errors.py`).

`load_wakes` (default `True`): a cavity's structure wake, if it has
one, is read directly from LAURA's own HDF5 wakefield format (see
`laura_fields.wake_from_laura_hdf5`) rather than via
`linac.resolve_wakes`'s SDDS-only path -- set `False` to skip this
(e.g. to inspect geometry only, or if a wake file is temporarily
unavailable).

Magnet gradient, roll, fringe gap (`hgap`, `fint`, `edge_order`) and CSR numerics (`csr_bins`,
`csr_sg_halfwidth`, `csr_n_slices`) are read from each magnet's own LAURA elegant declaration, so they
follow LAURA's export defaults. A cavity's `cell_length` comes from the LAURA cavity: its wake tables are
per cell.

#### Parameters
machine_module
    e.g. `laura_lattices.CLARA` -- passed to `LAURA(lattice=...)`; or an existing `LAURA` object, to import
    its current (possibly modified) state.
section_name
    e.g. `"S02"` -- a key of `LAURA(...).sections`.

## Numerical and implementation notes

### `_to_element_spec`

A real zero-length "RFCavity" marker exists in FERMI's lattice (HERFX, a phase reference,
not an accelerating structure) -- dropped like any other zero-length no-op, since an
unconditional kind="rf" here would divide by zero in LinacTracker's RF-kick formula.
