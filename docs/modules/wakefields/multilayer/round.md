# `slipstream.wakefields.multilayer.round`

[Source](../../../../src/slipstream/wakefields/multilayer/round.py) · [Documentation index](../../../README.md)

## Physics

Longitudinal and transverse dipolar wall impedance of an infinitely long, axisymmetric beam pipe made of concentric layers, by field matching in the frequency domain. Valid for any beam velocity. The formalism is B. Zotter's, in the notation of N. Mounet and E. Métral, "Impedances of an infinitely long and axisymmetric multilayer beam pipe: matrix formalism and multimode analysis", IPAC'10, TUPD050 (also HB2010, TUO1C02). Equation numbers below are those of the IPAC paper.

Each material has the relative permittivity of eq. (2) with a Drude conductivity, `eps1 = epsb + 1 / (j omega eps0 rho (1 + j omega tau))`, and radial propagation constant `nu = k sqrt(1 - beta^2 eps1)`, with `k = omega / (beta c)`. The longitudinal fields in each layer are combinations of `I_m(nu r)` and `K_m(nu r)` (eqs. 6, 7). Continuity of `E_s`, `H_s`, `E_theta` and `H_theta` (eqs. 9, 11) at every interface gives the coefficient `alpha_TM(m)` of the field reflected by the wall (eq. 14), and

- longitudinal, eq. (19): `Z = j L mu0 omega alpha_TM(0) / (2 pi beta^2 gamma^2)`
- dipolar, eq. (20) per unit source offset: `Z = j L Z0 k^2 alpha_TM(1) / (4 pi beta gamma^4)`

### Numerical method

The paper multiplies 4x4 matrices from the inside outwards. In double precision that product cancels badly for some multilayer pipes, so the same boundary conditions are solved differently.

- The 2x2 matrix `Y`, defined by `r k^2 (G_theta, -E_theta) / (j k) = Y (E_s, G_s)`, is carried from the unbounded layer inwards. It is continuous at interfaces, and exponentially growing terms never appear.
- `det Y` is carried alongside `Y`. Near a vacuum-like region it is smaller than the products of the entries of `Y` by about `1 / gamma^2` and cannot be recovered from them.
- A layer is crossed in steps with `ln(r_outer / r_inner) <= 0.5`. Where `|nu r| <= 1`, or the step is thin compared with `1 / |nu|`, the two radial solutions come from a power series in `ln r`. This avoids differences of nearly equal Bessel functions (1 nm coatings) and divisions by `nu^2` (layers near `beta^2 eps1 = 1`). Elsewhere they come from exponentially scaled Bessel functions, with Hankel's asymptotic series for `|z| >= 40`.
- In the determinant of the final matching to the vacuum field, the terms of order one that cancel down to `1 / gamma^2` (the electric and magnetic images) are removed analytically.

### Limits and conventions

- Time dependence `exp(+j omega t)`: a thick conducting wall has `Re Z = Im Z > 0` at large `gamma`, where its indirect space charge is negligible.
- Wall impedance is the total impedance minus the direct space charge. It includes the indirect space charge, which for a perfect conductor is `alpha_TM = K_m(k b / gamma) / I_m(k b / gamma)`.
- The transverse impedance is that of eq. (16), `(j / Q) int (E_x - v B_y) exp(jks) ds`, with no factor `1 / beta`. Divide by `beta` for conventions that include it.
- Only the monopole longitudinal and dipolar transverse terms are returned. The quadrupolar term of eq. (21), `k Z_long / (2 gamma^2)` per unit test offset, is not returned.
- Vacuum for `r < radius_m`. Layers are `(rho_ohm_m, tau_ps, thickness_m[, epsb])`, inside outwards; the last is unbounded and its thickness is ignored. A layer of infinite thickness is also unbounded, and the layers outside it are ignored. `rho = inf` is a dielectric or vacuum. `rho = 0` is rejected; use a very small value for a perfect conductor.
- Non-magnetic, no loss tangents, local Ohm's law (no anomalous skin effect), no surface roughness. Infinite length: no end effects.
- `gamma > 1`. Negative frequencies follow `Z(-f) = conj(Z(f))` (longitudinal) and `Z(-f) = -conj(Z(f))` (dipole). The result at `f = 0` is `nan`.
- When `omega b / (gamma v)` is several hundred, the wall is hidden by `exp(-2 omega b / (gamma v))`. Impedances below about 1e-300 ohm lose precision or come out as zero.

### Accuracy

`tests/test_multilayer_impedance.py` compares named hard cases with a high-precision (`mpmath`) solution of all continuity conditions as one linear system, which shares no code with the solver.

When the solver was written, it was also compared with such a reference (90-digit arithmetic) on random chambers: radius 1 mm to 10 cm, 1 Hz to 1e15 Hz, gamma 1.5 to 1e5, one to five layers of metals, poor conductors, dielectrics and vacuum, 1 nm to 20 cm thick.

| Random cases (per impedance) | Largest `abs(nu r)` | Largest relative error, longitudinal / dipole |
|---|---|---|
| 3800, any frequency | 9.8e5 | 1.5e-10 / 9.3e-10 |
| 1500, `abs(nu r)` forced into 1e4 to 1e6 | 9.8e5 | 5.7e-9 / 1.7e-9 |
| 1460, the same with lossless layers only | 1.0e6 | 2.1e-8 / 2.5e-8 |
| 490, above 1e6 | 5.5e7 | 1.5e-9 / 1.4e-9 |
| 270, above 1e6, lossless layers only | 1.5e7 | 1.0e-10 / 1.1e-10 |

The median relative error is about 1e-15, and 2e-14 for lossless layers above 1e6. The table leaves out screened and transparent walls (see below) and cases that underflow.

**`VALIDATED_MAX_ARGUMENT = 1e6`.** This is the largest `|nu r|` for which accuracy is claimed. Beyond it `check_conditioning` warns. The rows above 1e6 (up to 5.5e7) show no loss of accuracy either, so the warning is conservative; a good conductor reaches `|nu r|` of about 1e8 at 1e15 Hz in a 10 cm pipe.

Where relative accuracy is not available:

- A wall that is transparent, or screened by many decay lengths of vacuum, gives an impedance far below that of a perfectly conducting wall at the same radius. The error is then about `1e-14` of the conducting-wall value, whatever the size of the result.
- A lossless dielectric with a large argument is a long optical path, and near a resonance of a lossless structure the impedance is ill-conditioned. The three results above 2e-9 in the first three rows of the table are of this kind: the error is about three times the change the reference itself shows when one input moves by one unit in the last place.
- If the unbounded layer is lossless and within about `1e-12` of the Cherenkov threshold `beta^2 epsb = 1`, the dipole impedance depends logarithmically on the distance to the threshold. A change of one unit in the last place of `epsb` then moves it by about 0.1 %, and errors of up to 0.4 % were measured there. At a distance of `1e-10` the error is below `1e-9`.

## Usage

```python
import numpy as np

from slipstream.wakefields.chambers import RoundChamber
from slipstream.wakefields.multilayer.round import round_chamber_dipole_impedance, round_chamber_impedance

pipe = RoundChamber("coated", radius_m=5e-3, length_m=2.0, layers=[
    (1.7e-8, 0.027, 1e-6),        # 1 um copper
    (np.inf, 0.0, 2e-3, 9.5),     # 2 mm ceramic
    (7e-7, 0.0, 0.0),             # stainless steel to infinity (thickness ignored)
])
freq = np.logspace(3, 11, 201)
z_long = round_chamber_impedance(pipe, freq, gamma=1000.0)        # ohm
z_dip = round_chamber_dipole_impedance(pipe, freq, gamma=1000.0)  # ohm per metre of source offset
```

The result is an `Impedance` with one-dimensional NumPy arrays `freq_Hz`, `ReZ_ohm` and `ImZ_ohm`. For the dipole the real and imaginary parts are in ohm per metre.

### API reference

```python
VALIDATED_MAX_ARGUMENT = 1.0e6
def estimate_max_bessel_argument(chamber: RoundChamber, freq_Hz: np.ndarray, gamma: float) -> float: ...
def check_conditioning(chamber: RoundChamber, freq_Hz: np.ndarray, gamma: float, warn_factor: float=1.0) -> None: ...
def round_chamber_impedance(chamber: RoundChamber, freq_Hz: np.ndarray, gamma: float, check: bool=True) -> Impedance: ...
def round_chamber_dipole_impedance(chamber: RoundChamber, freq_Hz: np.ndarray, gamma: float, check: bool=True) -> Impedance: ...
```

### `estimate_max_bessel_argument`

The largest `|nu r|` over frequencies and material layers, where `r` is the outer radius of the layer, or the inner radius of the unbounded last layer. The vacuum inside the pipe and layers of zero thickness are not included.

### `check_conditioning`

Issues a `RuntimeWarning` that mentions the Bessel argument when the estimate exceeds `warn_factor * VALIDATED_MAX_ARGUMENT`. It does not stop the calculation. Both impedance functions call it unless `check=False`.
