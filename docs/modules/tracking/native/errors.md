# `slipstream.tracking.native.errors`

[Source](../../../../src/slipstream/tracking/native/errors.py) · [Documentation index](../../../README.md)

## Physics

Samples one static error per matched element instance. Absolute and fractional perturbations modify transport parameters; RF errors resolve differently for lumped ring RF and per-cavity models. Fiducial references preserve the unperturbed RF timing.

### Limits and conventions

- Error realization is construction-time, not fresh turn-by-turn noise.
- Occurrence-aware matching matters for repeated element names.
- Derived synchronous phase must be overridden explicitly rather than assigned as a stored lattice field.

### `Model and numerical conventions`

An ErrorSpec matches element names/types and draws one value per matched
instance. Absolute changes are additive; fractional changes scale the
element's design value. Sampling occurs once per realization.

apply_errors returns new element specifications with magnetic field and
alignment changes applied. It does not mutate the original list. RF phase,
voltage and frequency errors have separate resolution paths for lumped ring
RF and inline cavities.

### `_draw_unit`

Raw distribution sample, in units of `amplitude` (i.e. not yet
scaled by it) -- gaussian clipped at +/-`cutoff` (elegant's own
`gauss_rn_lim`: draw, reject and redraw if `|v| > cutoff`), uniform
in `[-1, 1]`, or exactly +/-1 for `plus_or_minus`.

## Usage

Create `ErrorSpec` rules, call `sample_errors` once per realization, and pass samples to a tracker or `apply_errors`. `resolve_rf_errors` supplies lumped RF overrides; `FiducialReference` stores calibration.

### API reference

```python
class ErrorSpec:
    ...
class SampledError:
    ...
def sample_errors(specs: list[ElementSpec], error_specs: list[ErrorSpec], generator: torch.Generator | None=None) -> list[SampledError]: ...
def apply_errors(specs: list[ElementSpec], sampled: list[SampledError]) -> list[ElementSpec]: ...
def resolve_rf_errors(sampled: list[SampledError], specs: list[ElementSpec] | None=None) -> dict[str, float]: ...
class FiducialReference:
    ...
    def times_for(self, specs: list[ElementSpec]) -> list[float]: ...
    def refer_phases(self, specs: list[ElementSpec]) -> list[ElementSpec]: ...
```

### `ErrorSpec`

An error rule representing supported `&error_element` fields.
Cross-rule `bind` and `sampled` behavior is not implemented.

`name_pattern`: `fnmatch`-style wildcard (`"BD"`, `"B?"`,
`"Q*"`) matched case-insensitively against `ElementSpec.name`.
`element_type`: optional additional filter against `ElementSpec.kind`
(`"quad"`/`"sext"`/`"bend"`/`"drift"`) -- `None` matches any.
`parameter`: one of `"K1"`, `"K2"`, `"ANGLE"`, `"DX"`, `"DY"`,
`"TILT"` (magnetic/alignment -- see `apply_errors`) or `"PHASE"`,
`"VOLT"`, `"FREQ"` (RF -- see `resolve_rf_errors`).
`amplitude`: absolute units (m for DX/DY, rad for ANGLE/TILT/PHASE, V
for VOLT, Hz for FREQ, elegant's own K1/K2 units) if `fractional=False`;
a dimensionless fraction of the element's own current value if
`fractional=True`.
`DX`, `DY` and `TILT` move a bend as a rigid body about its entrance. `TILT`
rolls the frame downstream of it too, as elegant's `TILT` does: a roll error
of a dipole does not steer the beam vertically, and elegant's `ETILT` is not
modelled (see `elements._misalign`).
`distribution`: `"gaussian"` (clipped at +/-`cutoff` sigma,
resampled if outside -- elegant's own `gauss_rn_lim`), `"uniform"`
(`[-amplitude, +amplitude]`), or `"plus_or_minus"` (exactly
+/-`amplitude`, coin-flip sign).

### `SampledError`

One resolved error draw -- `delta` is the actual applied change,
already resolved from `ErrorSpec`'s absolute/fractional distinction
(the same convention as elegant's `ParameterError` audit column).
`(name, occurrence)` identifies the exact element instance
(`ElementSpec.occurrence`, matching elegant's own `ElementOccurence`
-- e.g. `br14_simple.lte`'s 38 separate `BD`s are distinguishable).

### `sample_errors`

Draw one random error per `(ErrorSpec, matching element)` pair --
call once per realization (a whole ramp, or one FEL shot), using the
tracker's own shared `generator` (the exact convention
`NativeTracker._draw_noise` already establishes), outside any
compiled region. Matching is case-insensitive
`fnmatch`/`ElementSpec.kind` -- mirrors elegant's own wildcard
element-name matching.

### `apply_errors`

Returns a **new** `list[ElementSpec]` with every magnetic/alignment
`SampledError` (`K1`/`K2`/`ANGLE`/`DX`/`DY`/`TILT`) added
onto the matching `(name, occurrence)` element's own field -- multiple
errors on the same `(element, parameter)` sum. Elements with no
matching error pass through unchanged (same object, not a copy).

RF errors (`PHASE`/`VOLT`/`FREQ`) **also** resolve here now, onto
the matching `kind="rf"` or `kind="tdc"` (deflecting cavity) element's own
`phase_rad`/`voltage_V`/`frequency_Hz` field (same summing convention) -- this is what a
per-cavity RF error actually needs for ``NativeTracker(rf=
"per_element")`/`tracking.native.linac.LinacTracker`` (each real
cavity has its *own* phase/voltage, unlike the once-per-turn lumped
model). This coexists with, does not replace, `resolve_rf_errors`'s
global-override path -- that path is still what the *lumped* model
needs (an RF-kind `ElementSpec`'s own fields are never read there,
folded into a plain drift instead), so both mechanisms run off the
same `sampled` list and each is read by exactly one tracking mode.
A RF-parameter error matching any other element (a
misconfigured `ErrorSpec.element_type`, most likely) is silently
dropped here rather than writing a meaningless field -- the matching
magnetic/alignment error, if also present on that same element, still
applies.

### `resolve_rf_errors`

Sums `PHASE`/`VOLT`/`FREQ` `SampledError`s into
`{"phi_s": rad, "Vrf_V": volts, "omega_rf": rad/s}` -- `FREQ`
(elegant's own Hz convention) is converted to the angular-frequency
units `rf_kick`'s own `omega_rf` argument wants. With `specs`, a sample on a
deflecting cavity (`kind="tdc"`) is left out: it acts on that cavity through
`apply_errors` and does not move the ring cavity (`NativeTracker` passes its
element list). Without `specs` every sample counts. Applied by
`NativeTracker` as a **fixed** offset added to whatever `Vrf_V`/
`phi_s`/`omega_rf` it would otherwise use (nominal, or -- during a
ramp -- that turn's own ramp-scaled values) for the whole realization,
not re-resolved per turn. The radiation loss per turn that the lumped
kick subtracts stays the design `U0`, so a phase or voltage error changes
the energy balance of the reference particle, as in elegant.

### `FiducialReference`

The nominal reference established by `NativeTracker.fiducialize()`
-- see `PHYSICS.md`'s "Errors and fiducialization" section. Pass to
a *different*, error-perturbed `NativeTracker(fiducial=...)` so its
RF phase is measured relative to this frozen reference instead of
being (re-)derived from the perturbed beam's own timing -- elegant's
own `t_fiducial`/`phase_fiducial` idea (`phase_reference.c`).

`trajectory` is the nominal per-element-instance ``(x,px,y,py,tau,
delta)` state, index `i` = the state *entering* element `i``
(`trajectory[0]` is the fiducializing particle's own initial state,
`trajectory[-1]` the ring exit) -- available directly for a
downstream orbit-error diagnostic (subtract this from a perturbed
run's own per-element trajectory), not just used internally.
`element_t_s` holds, for every RF cavity and TDC, the mean arrival
time (seconds) at its entrance, keyed by `(NAME, occurrence)` with one
entry per appearance. Each such element's `phase_rad` is referred to its
own time (`-2 pi f t`), as elegant refers each cavity to the arrival of
the beam there, so the bunch centroid of the fiducial pass sees
`phase_rad` at every cavity.

`t_ref_s` is the mean arrival time at the end of the pass. It refers the
ring's lumped RF kick, which is applied there (the reference particle nets
zero energy per turn, as with elegant's `RFCA` `FIDUCIAL="tmean"` for a
cavity at the end of the line), and any cavity or TDC with
no entry in `element_t_s`. A reference built by hand as
`FiducialReference(trajectory, t_ref_s)` has no entries and refers
everything to one time.

Elements are matched by name and occurrence only. A reference therefore
belongs to the line it was made from, or to slices of that parsed element
list. A line parsed separately restarts its occurrence numbers, so a
cavity there that reuses a name takes the stored time of that name, and a
renamed cavity takes `t_ref_s`; neither is reported. To refer another line
to one time, pass `FiducialReference(trajectory, t_ref_s)`.

The stored time is that at the element's entrance. In an element with
length, a bunch moving against the reference shifts slightly between the
entrance and the kick; this matters only far from the reference momentum
at low energy.

Checked against closed forms (`tests/test_native_errors.py`) and, once,
against elegant 2026.3.0 (CPU, float64; p = 5 MeV/c, two thin `RFCA` of
0.5 MV at 3 GHz, `PHASE` 60 and 45, `CHANGE_P0=0`, 3 m and 2 m drifts,
`delta` 0.05): final `delta` agrees to 3.5e-8, against 2.7e-2 with one
time for both cavities.

## Numerical and implementation notes

### `Module constants`

ElementSpec field each RF error parameter resolves onto, for a
kind="rf" element -- see apply_errors's own docstring for why this
coexists with (does not replace) resolve_rf_errors's global-override
path: only the mode that actually reads a given mechanism uses it.
