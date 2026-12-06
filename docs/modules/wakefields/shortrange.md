# `slipstream.wakefields.shortrange`

[Source](../../../src/slipstream/wakefields/shortrange.py) · [Documentation index](../../README.md)

## Physics

Constructs a Gaussian-probe wake from impedance via inverse Fourier transformation, enforcing `Z(-omega)=conj(Z(omega))`. Intrabunch voltage comes from charge-histogram convolution; wake units are V/C and time is seconds.

### Limits and conventions

- Finite Gaussian probes can produce a small negative-time precursor; it is not automatically an invalid wake.
- FFT resolution/window and tracking bins are independent numerical choices.
- `Z` is linear between the table's frequencies and zero outside them. Start the table well below `1/t` for the longest
  time of interest, and end it above the probe's spectrum (several times `c/(2π sigma_s)`).
- A share of the spectrum below `f_low = 8/(n_points·dt)` is integrated directly: all of it at zero frequency, a quarter
  at `f_low/2`, none at `f_low`. This stops the slowly decaying tail of a resistive wall from wrapping around the window.
  It does not protect a resonant mode that still rings after half the window, wherever its frequency lies: lengthen the
  window until the table stops changing.
- Against closed forms on the default 66 ps window, at 20 ps (CPU, float64): longitudinal `Z = (1+j)√f` within 0.1 %;
  transverse thick wall within the table's own `2√(f_min·t)`. See `tests/test_transverse_wake_sign.py`.
- Out-of-window particles require explicit masking rather than edge-bin contamination.

### `Model and numerical conventions`

Physics for `wake_potential_from_impedance`: for a very short Gaussian
"probe" bunch of rms length sigma_s, the wake potential is the inverse
Fourier transform of Z_parallel(omega) multiplied by the bunch's
frequency-domain line density lambda~(omega) = exp(-omega^2 sigma_t^2 / 2),
sigma_t = sigma_s / c. Z_parallel is only known on the positive-frequency
grid; the negative-frequency side is filled in by the reality condition
Z(-omega) = conj(Z(omega)) before the inverse FFT.

An inverse FFT alone samples `Z` every `1/(n_points·dt)` and returns the wake
summed over all its images one window apart. For `Z` that diverges as
`1/√f` the `f = 0` sample has no value, and the sum is wrong by a constant of
order `1/√(window)`; for `√f` the `t^-1.5` tail wraps around. Both come from
the lowest frequencies. A share `cos^4(πf/2f_low)` of the spectrum below
`f_low = 8/window` is therefore integrated as a continuous Fourier integral
(trapezoidal rule on the table's own frequencies, filled in towards zero,
gathered onto 4097 frequencies), on 4097 times across the window, and
interpolated onto the output grid. The inverse FFT does the rest.

## Usage

Use `ShortRangeWake.from_impedance` or SDDS I/O, optionally `truncated`, and call `prepare` plus `set_fixed_bin_window` for stable cached tracking. `voltage_at` evaluates particle voltages; native tracker boundaries convert metre-valued tau.

### API reference

```python
def wake_potential_from_impedance(impedance: Impedance, sigma_s_m: float, dt: float=2e-15, n_points: int=1 << 15) -> tuple[np.ndarray, np.ndarray]: ...
def next_fast_fft_len(n: int) -> int: ...
def trim_wake(t: np.ndarray, W: np.ndarray, t_min: float, t_max: float) -> tuple[np.ndarray, np.ndarray]: ...
class ShortRangeWake:
    ...
    def from_impedance(cls, impedance: Impedance, sigma_s_m: float, dt: float=2e-15, n_points: int=1 << 15, trim: tuple[float, float] | None=None) -> 'ShortRangeWake': ...
    def from_sdds_file(cls, path: str | Path, t_column: str='t', w_column: str='W') -> 'ShortRangeWake': ...
    def to_sdds_file(self, path: str | Path) -> None: ...
    def truncated(self, t_min_s: float, t_max_s: float) -> 'ShortRangeWake': ...
    def set_fixed_bin_window(self, t_min_s: float, t_max_s: float) -> None: ...
    def prepare(self, dtype: torch.dtype, device: str | torch.device) -> None: ...
    def voltage_at(self, tau: torch.Tensor, charge_per_particle_C: torch.Tensor | float) -> torch.Tensor: ...
    overflow: torch.Tensor | None  # property
    def reset_overflow(self) -> None: ...
```

### `wake_potential_from_impedance`

Return (t [s], W [V/C]), t centered on 0, for a Gaussian probe bunch.

dt/n_points set the FFT's time resolution and window
(T = n_points*dt, Nyquist = 1/(2*dt)) -- independent of the bin size a
tracker later uses (resample/trim separately, see `trim_wake` and
`ShortRangeWake.set_fixed_bin_window`).

### `next_fast_fft_len`

Next power of 2 >= n. cuFFT (like every major FFT backend) only has
a fast mixed-radix decomposition for small-prime lengths; an unlucky
length with a large prime factor falls back to the much slower,
multi-kernel Bluestein algorithm. A wake's fixed convolution length
(n_bins + wake_table_length - 1) has no reason to land on a good
length by construction -- measured 122499 = 3^3*13*349 for one wake
table vs 122500 = 2^2*5^4*7^2 for another, one element longer, a ~4x
slowdown from that single-sample difference (profiled on the
transverse HALF dipole wake). Padding up is always safe for an
FFT-based linear convolution (only adds trailing zeros the convolution
never reads back, see set_fixed_bin_window's callers), so there's no
reason not to round up unconditionally.

### `trim_wake`

Keep only [t_min, t_max] -- a tracker (or elegant's WAKE element)
wants a compact table, not the full FFT window. A small negative
t_min is often wanted deliberately: a Gaussian-probe wake potential can
have a small acausal precursor before t=0 (a real feature of a
finite-length probe bunch, not a bug) -- elegant's WAKE element needs
ACAUSAL_ALLOWED=1 to accept it, `ShortRangeWake.voltage_at` handles it
natively.

### `ShortRangeWake`

A short-range wake potential table W(t) [V/C] on a uniform time grid.

Two options select how a particle meets the fixed bin window (both are plain dataclass fields, so
`dataclasses.replace(wake, deposit="cic")` makes a copy):

- `deposit`: `"ngp"` (default) rounds `tau` to the nearest bin and has no gradient to `tau`;
  `"cic"` (cloud in cell) spreads each particle over its two neighbouring bins with linear weights
  and reads the voltage back by linear interpolation, so `voltage_at` is differentiable in `tau`.
  Against the exact pairwise sum for a Gaussian bunch and a continuous causal wake, the NGP error
  halves when the bin width halves (first order) and the CIC error falls by four (second order);
  CIC was 6 to 50 times more accurate at bin widths of 0.4 to 0.05 bunch sigma. CIC needs a fixed
  window. The two agree exactly for particles sitting on bin centres.
- `monitor_overflow`: after `prepare`, `overflow` is a 0-d tensor holding the largest fraction of
  particles outside the window since `reset_overflow()`, updated in place (so it works inside a
  CUDA graph; read it when you want to, it costs no host synchronisation).

`t_s` may include a small negative "acausal precursor" -- expected for
a pseudo-Green-function wake from a finite-length probe bunch, not a bug.

### `ShortRangeWake.from_sdds_file`

Load a wake table written by `to_sdds_file` (default column
names) or a real elegant wake file with **free-form column
names** -- elegant's own `WAKE`/`RFCW` elements take the
column names as separate string parameters (`TCOLUMN=`,
`WCOLUMN=`/`WZCOLUMN=`, confirmed from `track_data.c`'s own
`wake_param`/`rfcw_param` tables -- neither has a built-in
default of `"t"`/`"W"`, that's only this module's own
`to_sdds_file` convention), so a real file (e.g. an `RFCW`'s
combined wake file with `t`/`Wx`/`Wy`/`Wz` columns) needs
the actual column name passed explicitly.

### `ShortRangeWake.set_fixed_bin_window`

Fix the per-turn charge-binning window instead of resizing it to
the bunch's instantaneous tau range every turn.

Tracking calls the wake convolution once per turn; with a dynamic
window the FFT size changes every turn, so the wake table's own FFT
(which never changes) can't be cached and gets recomputed every
single turn -- the dominant cost of a multi-thousand-turn run. A
fixed window makes the convolution length constant, so the wake's
FFT is computed once here and reused for every subsequent
`voltage_at` call. Particles landing outside the window are
dropped from the shared charge histogram (so a rare transient
outlier can't pile artificial charge onto the edge bin and kick off
a numerical runaway -- clamping them into the histogram instead of
dropping them did exactly that in an earlier version); they still
get a voltage back, read from the nearest edge bin. Choose the
window generously (a handful of expected rms bunch lengths) so
drops stay rare.

### `ShortRangeWake.prepare`

Precompute the fixed window's wake FFT for a given dtype/device
ahead of time (no-op if no fixed window is set). Call this once
before tracking, especially before wrapping the per-turn step in
`torch.compile` -- `voltage_at`'s fixed-window path assumes
this has already been done and never computes the FFT lazily
itself, since a first-call-computes-and-caches pattern is exactly
the kind of thing that graph-breaks under dynamo.

### `ShortRangeWake.voltage_at`

Voltage [V] felt by each particle from the present bunch's own
short-range wake.

Bins `tau` onto the same absolute dt-grid as the wake table (bin k
and wake sample k both sit at time k*dt from a common t=0),
convolves, and reads the result back at each particle's own bin.

With a fixed window the shapes are static and nothing is read on the host, so the call can be
captured in a CUDA graph; the nearest-bin result is bit-for-bit what it was before `deposit` existed.
Without one, the window follows the live `tau` range through `.item()` calls: that cannot be
captured, and during a capture it raises a `RuntimeError` naming `set_fixed_bin_window` (a host read
there would otherwise invalidate the capture and the CUDA context). A particle outside the fixed
window contributes no charge (CIC: only the part of it that falls inside) and reads the edge bin.
