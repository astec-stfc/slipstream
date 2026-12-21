# `slipstream.tracking.native.linac`

[Source](../../../../src/slipstream/tracking/native/linac.py) · [Documentation index](../../../README.md)

## Physics

Tracks one canonical single pass through ordered elements, with inline RF and optional structure wakes, LSC and CSR. By default the reference momentum follows the bunch centroid after elements. Ring equilibrium damping, excitation and IBS are not applied.

Opt-in [local dipole radiation](radiation.md) adds classical loss and Gaussian
ISR for aligned pure dipoles with a fixed reference (`always_change_p0=False`).

### Limits and conventions

- CSR requires CSR-enabled specs; `lsc=True` acts in finite-length elements, once per element at its exit, in free space
  unless `pipe_radius_b_m` is given ([model](collective.md#lsc_delta_kick)).
- Fast collective grids and preceding-bend drift-tail approximations require convergence checks.
- Misaligned bends retain a lumped exit collective kick instead of subcycling.
- Changing a source reference energy must refresh energy-dependent bend offsets.

### Comparing transport with elegant

For a comparison with collective effects off:

- Set `LSC_BINS=0` on every `CSRDRIFT` as well as `CSR=0`. elegant applies longitudinal space charge in a `CSRDRIFT`
  whenever `LSC_BINS > 0`, whatever its `CSR` flag (`track_through_driftCSR` in `csbend.c`). The lattice importer does
  not read `LSC_BINS`; Slipstream applies LSC only with `LinacTracker(lsc=True)`. Also set `LSC=0` on `LSCDRIFT` and
  other elements, and switch `ISR` and `SYNCH_RAD` off in both codes.
- Match the bend integration. The importer does not set it, so pass `n_kicks_bend` equal to the deck's `N_SLICES`
  (the default is 4).
- Reference momentum needs no special setting. With `always_change_p0`, elegant matches it to the bunch after every
  element except `TRCOUNT`, so also ahead of the first magnet when the beamline starts with `CHARGE`, `MARK`, `WATCH`
  or another zero-length element. The importer drops those and sets `ElementSpec.match_p0_at_entrance` on the first
  spec, and `LinacTracker` matches there. This matters when the incoming mean `delta` is not zero.

Validated by `tests/test_chicane_csr_off.py` against elegant 2026.3.0 (CPU, float64): a synthetic chicane of four
0.2 m, 0.13 rad dipoles with edges and fringe field at 190 MeV, `n_kicks_bend=8`, 20000 particles compressed from 398
to 22 µm rms length. With `LSC_BINS=0` every particle agrees to 1e-12 m in `x` and `y` and 1e-10 m in `tau`, and the
projected normalised emittance is 0.746 µm in both codes. With only `LSC_BINS=20` changed, elegant gives 0.879 µm.

### `Model and numerical conventions`

Single-pass linac/FEL tracking. Distinct from `NativeTracker` (ring:
requires a `Lattice`, loops `n_turns`, applies ring-average radiation
damping/excitation and optional IBS every turn) because a single pass is a
genuinely different physics regime, not a special case of a ring with
`n_turns=1`. See the [native tracking guide](../../../tracking_native.md).

- No periodicity -- one pass through an ordered element list, no turns.
- The reference energy continuously tracks the beam's own centroid
  (`always_change_p0`, elegant's own run-level convention): after every
  element, not just RF cavities with `CHANGE_P0=1`, and before the first one
  if its spec has `match_p0_at_entrance`. This
  generalizes the per-cavity `change_p0` this module already has
  (`elements._rf_cavity_kick`) via the shared
  `elements._match_energy_to_centroid`.
- No equilibrium radiation damping/excitation and no IBS -- both are
  ring-average, asymptotic-equilibrium concepts with no meaning over one
  pass, and forcing a ring-only `Lattice` onto a linac section is a real
  correctness hazard (`Vrf_V=0` makes `Lattice.phi_s` raise
  `ZeroDivisionError`). `LinacTracker` needs no `Lattice` at all.
- Local dipole ISR is available within the limits in [radiation](radiation.md).
  Transverse deflecting cavities remain unsupported.

Section "joining" (CLARA's own multi-`.lte`, bunch-dump-chained
convention) needs no new mechanism: track through one section's `specs`,
then feed its output beam + reference energy as the next section's
injection beam + energy (``beam2, E2 = tracker2.track(*tracker1.track
(beam1))`), or concatenate multiple `parse_elegant_lattice(...)``
results into one `specs` list for a single combined run.

### `_apply_collective_kick`

LSC (if `lsc`, over this element's own `length_m`) and/or CSR
(if `csr`, at bending radius `csr_rho_m` -- caller already resolves
this from either the element's own `ElementSpec.csr` bend or an
inherited `csr_drift_rho_m` carry, see `_maybe_collective_kick`)
applied to this element's `delta` column -- see `collective.py` for
both kernels' derivation. Applied once per element, using that
element's own total length (not sub-cycled at Yoshida-sub-slice
granularity

`csr_drift_start_m` (`None` for a real CSR bend, using its own
static `csr_length_m` unchanged) marks a `CSRDRIFT`-carried drift:
its CSR-active length is capped live, ``clamp(overtaking_length_m -
csr_drift_start_m, 0, csr_length_m)` where `overtaking_length_m =
(24*sigma_z*csr_rho_m^2)^(1/3)` (elegant's own `csbend.c``
`CSRDRIFT_OVERTAKINGLENGTH` formula) uses the beam's *live*
`particles6`-own bunch length -- real elegant's steady-state
treatment shielding-cuts off once the bend's own radiation has slipped
past the bunch. `torch.clamp`, not a Python `if`, over this live
value -- see `lsc_delta_kick`'s own "Clamped, not branched" note for
why (`torch.compile` graph-breaks on a Python branch over a live
tensor).

`fast_collective_effects` (default `False`, zero behavior change)
swaps in the fixed-bin-grid kernels

### `_maybe_collective_kick`

Skip the collective-kick computation entirely when neither is
active for this element -- `lsc`/`csr` are fixed per-instance
Python bools and `p.csr`/`p.csr_drift_rho_m` fixed per-element ones
(all resolved at `torch.compile` trace time, same as
`always_change_p0`). A CSR-flagged bend uses its own `length`/
`angle` for `rho_m` (no live cutoff, `csr_drift_start_m=None`); a
drift carrying a `csr_drift_rho_m` (a real `CSRDRIFT` tail, see
`ElementSpec`'s own docstring) uses that inherited radius with a live
overtaking-length cutoff instead.

### `_track_dipole_subcycled`

A real dipole (`p.angle != 0`), transported and CSR/LSC-kicked in
`p.n_kicks` equal slices instead of one lumped end-of-element kick --
mirrors elegant's own `CSRCSBEND` (``T1[iBin] *= CSRConstant *
csbend->length / csbend->nSlices``, recomputed against the live bunch
at *each* slice, same `nSlices` the geometric integration already
uses). `_apply_collective_kick`'s own single-lumped-kick default
freezes the line-density estimate at the bend's *exit* even though a
chicane can compress the bunch by an order of magnitude across one
bend -- this reuses the live, evolving distribution instead.

Bit-identical geometric transport to the un-subcycled path with
collective effects off: `track_element`'s own `n_kicks` loop is
`for _ in range(n_kicks): drift(ds*df); kick(ds*kf)` with
`ds=length/n_kicks` -- calling it `n` times at
`length/n, angle/n, n_kicks=1` reproduces that *exact* same `ds`/
`h=angle/length` sequence (edges/misalignment untouched, gated to
only the first/last sub-call), so `p.offset` (the whole-element
reference-particle discretization residual, computed once in
`_build_params` at `nk=n_kicks`) is still the right correction to
subtract at the end -- no separate per-slice offset needed.

Only entered for `p.dx == p.dy == p.tilt == 0` (see
`_track_one_element`'s own gating) -- a misaligned dipole falls back
to the single-lumped-kick path instead of this function, since
`track_element`'s misalign transform isn't independently gateable
per side the way `edge{1,2}_effects` already is. A real, narrow,
documented gap, not a silently wrong answer.

### `_track_one_element`

One element's worth of work -- transport, then (if active) the
collective kick, then (if `always_change_p0`) recentering. This is
the single unit `LinacTracker(compile=True)` compiles for a
magnetic/drift element (`self._step_fn`), **not** the whole per-pass
loop: compiling the whole 182-element real-CLARA pass as one graph
OOM-killed WSL/CUDA after ~15 minutes even with LSC/CSR off (

**Never compiled for an RF-kind element** (`LinacTracker.__init__`
always passes the plain, uncompiled version as `rf_step_fn`): a real
CLARA cavity's own `N_KICKS` (e.g. L02's real 360) would let dynamo
unroll `elements._rf_cavity_kick`'s `for ik in range(n_kicks):`
loop into one enormous trace, minutes of pure CPU-side Inductor
codegen. Instead `compile_rf_sub_kicks` compiles **one RF sub-kick**
(`elements._rf_one_sub_kick`) reused across every `ik` and cavity,
while this outer function and the `ik` loop stay eager -- "compile
the small reused inner unit, not the loop around it", recursed one
level down from this function's own existence. See docs/tracking_native.md
for the compile-time/runtime numbers this bought.

`compile_collective_chunks` (default `False`) is the same
principle recursed into `collective.py`'s own LSC/CSR row-chunk
loops. Unlike `compile_rf_sub_kicks`, this applies regardless of
element kind (LSC/CSR act on RF elements too).

`fast_collective_effects` (default `False`) swaps in the
fixed-bin-grid LSC/CSR kernels -- see `_apply_collective_kick`.
Bound into `self._step_fn`/`self._rf_step_fn` via the same
`functools.partial` as `compile_collective_chunks`, not re-passed
on every `.track()` call.

### `_track_single_pass`

One pass through every element -- a plain, always-eager Python loop
calling `step_fn` for a magnetic/drift element or `rf_step_fn` for
an RF-kind one (see `_track_one_element` for why compilation happens
there, per element, not by wrapping this whole loop).
`charge_per_particle_C` is only read by a wake-carrying element (a
no-op for a beamline with no wakes). `lsc`/`csr` (default
`False`) apply the two `collective.py` kernels once per element.

### `LinacTracker._set_reference_energy`

Update entrance energy and cached magnet reference offsets together.

Source handoffs may change energy after construction. Never mutate
`reference_offset`'s shared cached CPU tensor; each refreshed offset
is an owned tensor with the original shape, dtype and device.

### `LinacTracker._track_design_reference`

One pass against a *fixed* reference-energy profile (`(len(specs) + 1,)`, entering
every element, e.g. the `energy_trajectory` of a nominal `track(return_trajectory=True)`)
instead of `always_change_p0`'s beam-mean reference: magnets keep their design strengths and a
beam whose energy errs carries that error in `delta` (dispersion, R56 arrival-time and
path-length effects are then real). What a jitter/error study needs -- `always_change_p0`
would re-scale every magnet to the jittered beam and absorb the error. `tau` is then the
arrival time relative to the *design* particle. Eager (no `torch.compile` variant of this loop).
The profile does not record an entrance match (`match_p0_at_entrance`), so take it from a
nominal bunch with zero mean `delta`.

## Usage

Construct `LinacTracker(specs, energy_eV, ..., bunch_charge_C=...)` and call `track(particles6, return_trajectory=...)`. Set `always_change_p0`, collective toggles, integration slices/order, dtype/device and compilation options explicitly as needed; `resolve_wakes` loads attached paths.

### API reference

```python
def resolve_wakes(specs: list[ElementSpec], base_dir: str | Path='.') -> list[ElementSpec]: ...
class LinacTracker:
    ...
    def __init__(self, specs: list[ElementSpec], energy_eV: float, mc2_eV: float=ELECTRON_MASS_EV, device: str | torch.device | None=None, dtype: torch.dtype=torch.float64, n_kicks: int=1, n_kicks_bend: int=4, integration_order: int=4, compile: bool=False, compile_mode: str | None=None, always_change_p0: bool=True, errors: list[SampledError] | None=None, fiducial: FiducialReference | None=None, bunch_charge_C: float=0.0, lsc: bool=False, csr: bool=False, pipe_radius_b_m: float | None=None, lsc_radius_factor: float=1.7, csr_softening_m: float | None=None, compile_collective_chunks: bool | None=None, fast_collective_effects: bool=False, dipole_collective_subcycle: bool=False, csr_transient: bool=False, csr_drift_model: str='overtaking', generator: torch.Generator | None=None, lsc_bins: int | None=None, lsc_smooth_passes: int | None=None): ...
    def track(self, particles6: torch.Tensor, return_trajectory: bool=False, reference_energy_eV: torch.Tensor | None=None) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...
    def fiducialize(self, particles0: torch.Tensor) -> FiducialReference: ...
    def with_settings(self, k1: dict | None=None, k2: dict | None=None, kick_x: dict | None=None, kick_y: dict | None=None, voltage_V: dict | None=None, phase_rad: dict | None=None) -> LinacTracker: ...
    def with_wake_windows(self, window_s: tuple[float, float] | None=None, particles6: torch.Tensor | None=None, margin: float=0.5, deposit: str='ngp', monitor_overflow: bool=False) -> LinacTracker: ...
    def wake_overflow(self) -> torch.Tensor | None: ...
    def reset_wake_overflow(self) -> None: ...
```

### Wake conventions

Wake tables are per cell: `ElementSpec.cell_length` (`CELL_LENGTH`) sets how much of the table each sub-kick applies
(`length / cell_length / n_kicks`, see `elements.md`). `LinacTracker.track` gives any `TransverseWake` that has no fixed bin window one from the
time span of the first bunch tracked (plus half that span each side); set `set_fixed_bin_window` yourself for a bunch that changes length a lot.

### `resolve_wakes`

Returns a **new** `list[ElementSpec]` with every `kind="rf"`
element's wake *metadata* (plain strings, see `ElementSpec`'s own
docstring) resolved into real, loaded `wake`/`transverse_wake_x`/
`transverse_wake_y` objects (`ShortRangeWake`/`TransverseWake`,
via their own `from_sdds_file`) -- a one-shot construction-time
transform, mirroring `errors.apply_errors`. `base_dir` resolves a
relative `WAKEFILE=` path (relative to the `.lte`'s own
directory). An element with no `wakefile` set passes through
unchanged. A missing `wake_w{x,y,z}_column` simply skips that plane.

### `LinacTracker`

Tracks a plain `(N, 6)` particle tensor (columns `x, px, y, py, tau, delta` -- see the element model description) through **one
pass** of `specs` (`lattice_import.parse_elegant_lattice`'s
output, in beamline order). No `Lattice`, no turns -- see this
module's own docstring for why a linac single pass is a genuinely
different regime from `NativeTracker(rf="per_element")` at
`n_turns=1`.

Every `kind="rf"` element in `specs` (elegant's `RFCA`/`RFCW`
only) gets its own inline kick at its actual `s`-position
(`elements._rf_cavity_kick`, reused from the ring tracker's own
`rf="per_element"` machinery).

`always_change_p0` (default `True`, matching real CLARA's own
`&run_setup` convention) reproduces elegant's run-level
`always_change_p0`: after every element (not just RF cavities), the
reference momentum recenters on the beam's own current mean momentum
(`elements._match_energy_to_centroid`). When `True`, every RF
element's own `ElementSpec.change_p0` is overridden to `False`
(redundant otherwise, since the always-mode already recenters after
that same element). `always_change_p0=False` instead honors each RF
element's own real `CHANGE_P0` value, identical to
`NativeTracker(rf="per_element")`'s per-cavity model without turns.

If the first spec has `match_p0_at_entrance` (set by the elegant importer, see [lattice import](lattice_import.md)),
`True` also matches before that element, so every magnet has the same reference. Entry 0 of the returned
`energy_trajectory` stays the constructor's `energy_eV`, the reference of the input particles.

`n_kicks`/`n_kicks_bend`/`integration_order`/`compile`/
`compile_mode` mirror `NativeTracker`'s own constructor parameters.

`errors`/`fiducial` reuse `tracking.native.errors` directly --
`errors.apply_errors` resolves `PHASE`/`VOLT`/`FREQ` errors
onto a matching `kind="rf"` or `"tdc"` element's own field (per-cavity RF
jitter studies), and `fiducialize()` below mirrors
`NativeTracker.fiducialize()`, generalized to this tracker's own
`always_change_p0` setting. `fiducial=` (from a different,
unperturbed sibling `LinacTracker`'s `fiducialize()`) freezes the
RF phase reference this tracker measures against, **per cavity**:
every `kind="rf"` and `"tdc"` element's own `phase_rad` gets an
additional `-omega_rf*t` term (that element's own `omega_rf`, and its
own reference arrival time `t`, see
[`FiducialReference`](errors.md#fiducialreference)) before
`_build_params` sees it.

Per-bend incoherent radiation is opt-in for the [bounded pure-dipole model](radiation.md). CSR and the supported RF
focusing branches are optional local element effects.

`bunch_charge_C` (default `0.0`) is this pass's single-bunch
charge -- not `NativeTracker`'s own circulating `bunch_current_A`,
since there's no "current" for one pass.
`charge_per_particle_C = bunch_charge_C / n_particles` is computed
lazily in `.track()`, as a new 0-d tensor on every call: autograd saves it,
so refilling one shared tensor in place would invalidate the backward of an
earlier pass (two charged passes summed into one loss). `_set_reference_energy`
likewise replaces the stored reference-energy tensor. Every wake-carrying
element's wake object gets `.prepare(dtype, device)` called once here.

`lsc`/`csr` (both default `False`) turn on the two
`collective.py` kernels. `csr=True` only affects elements with
`ElementSpec.csr=True` (`CSRCSBEND`/`CSRCSBEN`); `lsc=True`
applies to every element with nonzero length, matching real elegant's
"LSC acts continuously along the beamline" physics.
`pipe_radius_b_m`/`lsc_radius_factor`/`csr_softening_m` mirror
`collective.lsc_delta_kick`/`collective.csr_steady_state_delta_kick`'s
own parameters.

`lsc_bins` (integer of at least 2) and `lsc_smooth_passes` (integer of at least 0) set the grid of the LSC model and
its binomial `(1,2,1)/4` density smoothing. `None` (default) keeps each kernel's own: 2048 bins, with 512 passes for
`fast_collective_effects=True` and a Gaussian of Silverman's bandwidth for `False`. An integer `lsc_smooth_passes`
replaces either smoothing. Both apply to free space with either setting and to the pipe formula with
`fast_collective_effects=True`; with `pipe_radius_b_m` and `False` there is no grid and construction raises
`ValueError`. The smoothing limits the resolution, so vary these and the particle number to check convergence. The
rms width of `p` passes is `sqrt(p / 2)` bins and the bins span the live bunch, so doubling `lsc_bins` at fixed passes
halves the width in metres. See the [error table](collective.md#lsc_delta_kick_fast). The CSR grid is set separately
(`ElementSpec.csr_bins`).

`compile_collective_chunks` (default `None`) enables the compiled
exact LSC/CSR chunk bodies on CUDA even when outer transport compilation
is disabled; on CPU it follows `compile`. Pass `True` or `False`
explicitly to override that default. This keeps the pairwise kernels'
particle-count/dtype specialization independent from per-element transport
specializations.

`fast_collective_effects` (default `False`) swaps `lsc`/`csr`
to the fixed-bin-grid approximations

`csr_transient=True` selects the binned entrance-transient bend model;
`csr_drift_model="overtaking" | "stupakov" | "retarded"` selects downstream
drift treatment. Transients and non-default drift models require `csr=True`
and `fast_collective_effects=True`. See [model settings](../../../model_settings.md)
for a selection table and runnable comparisons. Construct a new tracker to
change these choices; element parameters retain their construction-time settings.

`dipole_collective_subcycle` (default `False`) applies the LSC/CSR
kick `n_kicks_bend` times per real dipole (at `length/n_kicks_bend`
each, against the live bunch at that point) instead of once, lumped,
over the whole magnet -- see `_track_dipole_subcycled`. Mirrors real
elegant's own `CSRCSBEND` (same `nSlices` for both the geometric
integration and the CSR wake). A no-op for a misaligned dipole
(`DX`/`DY`/`TILT` != 0), which still uses the lumped kick.

### `LinacTracker.track`

One pass. Returns `(particles6_out, energy_eV_out)` --
`energy_eV_out` is a 0-d tensor, the beamline's own exit
reference energy.

`return_trajectory=True` additionally returns a stacked
`(len(specs)+1, N, 6)` particle-state tensor **and** a stacked
`(len(specs)+1,)` reference-energy tensor, both for the state
entering every element (index 0 is the injection state/energy,
index -1 the beamline exit) -- a stand-in for CLARA-style
`WATCH` diagnostic points, and the direct input to
`linac_twiss.twiss_from_trajectory`. Reuses `self._step_fn`
(the same per-element step `return_trajectory=False` calls) for
each element's own physics -- only the trajectory bookkeeping (a
growing Python list + a final `torch.stack`) stays uncompiled.

### `LinacTracker.with_settings`

A copy of the tracker in which every element of each named family (names are case-insensitive;
all occurrences) takes the given float or tensor: `k1`, `k2` for any magnet that is not an RF cavity or
a corrector, `kick_x` for `HKICK`, `kick_y` for `VKICK`, `voltage_V` and `phase_rad` for RF and for a transverse deflecting cavity (`kind="tdc"`).
Unknown names raise `KeyError`; a setting that does not apply to the element's kind raises
`ValueError`. The copy shares the original's compiled step functions and replaces only the
per-element parameter list, so the original is unchanged.

A tensor is moved to the tracker's device and dtype and stored as is, so it keeps its autograd
history and is read at every `track` call. This is what lets one captured CUDA graph replay a
scan: write each new value into the static tensor with `copy_` or `fill_`. For `phase_rad` the
fiducial shift `omega_rf * t`, with `t` that element's reference arrival time, is not folded into the tensor (that would be evaluated once,
at construction); it is kept in `_ElementParams.phase_shift_rad` and subtracted when the cavity
is applied. An override replaces the value including any sampled error. `_set_reference_energy`
keeps the build-time reference offset of a magnet whose `k1` or `k2` is a tensor, because
recomputing it would read the tensor on the host; the offset is zero for a straight magnet. The
bends' `csr_substeps` receive the same override.

### `LinacTracker.with_wake_windows`

A copy of the tracker in which every longitudinal and transverse wake uses one fixed time window,
so that a pass with wakes has static shapes and no host synchronisation and can be captured in a
CUDA graph. Without it the longitudinal window follows the live `tau` range (`.item()` calls) and
the transverse window is frozen from the first bunch tracked (and set on the user's own wake
object); neither of those behaviours changes when this method is not used.

Pass the window as `window_s=(t_min, t_max)` in seconds (`tau / c`), or a representative bunch as
`particles6` to size it as the `tau` extent plus `margin` times that extent on each side (a host read:
do it before capture). Exactly one of the two is required. The wake objects are copied
(`dataclasses.replace`), prepared for the tracker's dtype and device, and shared between elements
that shared them, so the original tracker and any other user of the same wake are untouched. Charge
outside the window is dropped and a particle outside it reads the edge bin, so size the window for the
whole line; `monitor_overflow=True` records the largest outside fraction, read with
`wake_overflow()` (a 0-d tensor, `None` if nothing is monitored) and cleared by
`reset_wake_overflow()`. `deposit="cic"` gives the wakes a gradient to `tau`
(see `ShortRangeWake`). A transverse wake with no window raises during capture instead of reading
the bunch on the host. Not exercised: `compile=True` with monitored wakes.

### `LinacTracker.fiducialize`

Establish the nominal reference this tracker's current
beamline/RF produces, for a different, error-perturbed
`LinacTracker` to freeze against (pass as its own `fiducial=`)
-- mirrors `NativeTracker.fiducialize()`.

On a tracker without a `fiducial=` of its own, the pass refers each
cavity and TDC to the bunch's arrival there as it goes, so a tracker of
the same line built with the result reproduces the pass exactly.

## Numerical and implementation notes

### `LinacTracker`

Compile the PER-ELEMENT step, not the whole per-pass loop -- see
_track_one_element's docstring. self._step_fn is also reused
directly by the return_trajectory=True path and fiducialize()
below, so both get the same per-element compiled speedup.

### `LinacTracker`

Bounded by the number of distinct element configurations in
specs (a loose over-estimate: real lattices repeat magnet
types) -- past dynamo's default recompile_limit, further
distinct elements silently fall back to eager.

### `LinacTracker`

collective_chunks (independent of `compile`) and
fast_collective_effects bound via partial before wrapping in
torch.compile -- both fixed per-instance, never re-passed per.track() call.

### `LinacTracker`

RF-kind elements: this OUTER function is never compiled (avoids
dynamo unrolling elements._rf_cavity_kick's own N_KICKS loop),
but when compile=True the INNER per-sub-kick body still gets
compiled, reused across every ik and cavity.

### `LinacTracker`

0-d tensors, not plain floats -- repeated.track() calls (e.g. a
Monte Carlo jitter study) must not force a recompile per
distinct injection energy.
