"""Resistive-wall impedance of an axisymmetric multilayer beam pipe by field matching.

Notation and equation numbers follow N. Mounet and E. Metral, IPAC'10, TUPD050 (Zotter's formalism).
The paper multiplies 4x4 matrices of growing and decaying Bessel functions from the inside outwards,
which cancels catastrophically in floating point. Here the same boundary conditions are instead
carried from the outermost layer inwards as a 2x2 matrix ``Y`` that ties the tangential fields
together at one radius::

    r k^2 (w_e, w_g) = Y (e, g)

``e`` and ``g`` are the radial amplitudes of E_s and G_s = Z0 H_s (eqs. 6, 7), and
``w_e = G_theta / (j k)``, ``w_g = -E_theta / (j k)`` are given by eqs. (11) and (9). All four are
continuous at an interface, so ``Y`` is too. Crossing a layer inwards is a Moebius transformation of
``Y`` that contains no exponentially growing quantity.

Time dependence is exp(+j omega t), fields travel as exp(-j k s) with k = omega / (beta c), and the
layers are non-magnetic. See docs/modules/wakefields/multilayer/round.md.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.special import ive, kve

from ..chambers import RoundChamber, layer_fields
from ..impedance import Impedance

C_LIGHT = 299792458.0  # m/s
MU0 = 1.25663706212e-6  # H/m
EPS0 = 1.0 / (MU0 * C_LIGHT**2)  # F/m
Z0 = MU0 * C_LIGHT  # ohm

VALIDATED_MAX_ARGUMENT = 1.0e6  # largest |nu r| for which accuracy is claimed; how it was checked: see the docs

_ASYMPTOTIC_FROM = 40.0  # |z| from which Hankel's expansion replaces SciPy
_ASYMPTOTIC_TERMS = 18
_TAYLOR_TERMS = 24
_MAX_LOG_STEP = 0.5  # largest ln(r_outer / r_inner) crossed in one step
_CHUNK = 4096  # frequencies solved at once; bounds the memory of long scans
_THRESHOLD_GUARD = 1.0e-30  # smallest |nu_hat^2| gamma^2 of the unbounded layer (Cherenkov threshold)


def _materials(chamber: RoundChamber) -> list[tuple[float, float, float, float, float]]:
    """``(inner radius, thickness, conductivity, tau in s, epsb)`` of each layer, inside outwards.

    The list ends at the unbounded layer: the last one, or the first of infinite thickness.
    """
    if not chamber.layers:
        raise ValueError("chamber needs at least one layer")
    if not 0.0 < chamber.radius_m < math.inf:
        raise ValueError("chamber radius_m must be positive and finite")
    radius = float(chamber.radius_m)
    materials = []
    for number, layer in enumerate(chamber.layers):
        rho, tau_ps, thickness, epsb = layer_fields(layer)
        last = number == len(chamber.layers) - 1 or thickness == math.inf
        if not rho > 0.0:
            raise ValueError("layer resistivity must be positive (use inf for a dielectric)")
        if not (0.0 <= tau_ps < math.inf and math.isfinite(epsb)):
            raise ValueError("layer tau_ps must be finite and not negative, and epsb finite")
        if not last and not thickness >= 0.0:
            raise ValueError("layer thickness must not be negative")
        materials.append((radius, 0.0 if last else float(thickness), 1.0 / rho, tau_ps * 1e-12, float(epsb)))
        if last:
            break
        radius += materials[-1][1]
    return materials


def _kinematics(freq_Hz, gamma: float) -> tuple[np.ndarray, np.ndarray, float]:
    """``|f|`` of the nonzero frequencies, the wave number k = omega / v and beta."""
    freq = np.abs(np.asarray(freq_Hz, dtype=float).ravel())
    freq = freq[freq > 0.0]
    if not np.all(np.isfinite(freq)):
        raise ValueError("frequencies must be finite")
    if not 1.0 < gamma < math.inf:
        raise ValueError("gamma must be finite and exceed 1")
    beta = math.sqrt((1.0 - 1.0 / gamma) * (1.0 + 1.0 / gamma))
    return freq, 2.0 * np.pi * freq / (beta * C_LIGHT), beta


def _layer_medium(omega, gamma: float, beta: float, sigma: float, tau: float, epsb: float):
    """eps1 of eq. (2), nu_hat^2 = 1 - beta^2 eps1 and nu_hat = nu / k with Re, Im >= 0."""
    eps_drude = -1j * sigma / (omega * EPS0 * (1.0 + 1j * omega * tau))
    # written so that nothing cancels as gamma grows and eps1 -> 1
    nu_hat_sq = 1.0 / gamma**2 - beta**2 * ((epsb - 1.0) + eps_drude)
    nu_hat = np.sqrt(nu_hat_sq)
    nu_hat = np.where(nu_hat.imag < 0.0, nu_hat.conj(), nu_hat)  # lossless: sqrt of a "-0j" argument
    return epsb + eps_drude, nu_hat_sq, nu_hat


def _scaled_bessel(m: int, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``I_n(z) exp(-z)`` and ``K_n(z) exp(z)`` for the orders n = |m-1|, m, m+1 (Re z, Im z >= 0)."""
    z = np.asarray(z, dtype=complex)
    i = np.empty((3,) + z.shape, dtype=complex)
    k = np.empty_like(i)
    large = np.abs(z) >= _ASYMPTOTIC_FROM
    near, far = z[~large], z[large]
    for row, order in enumerate((abs(m - 1), m, m + 1)):
        i[row, ~large] = ive(order, near) * np.exp(-1j * near.imag)  # ive removes only exp(|Re z|)
        k[row, ~large] = kve(order, near)
        # Hankel's expansion; SciPy loses accuracy, then returns nan, at very large |z|
        term = np.ones_like(far)
        plus, minus = term.copy(), term.copy()
        for q in range(1, _ASYMPTOTIC_TERMS):
            term = term * (4 * order**2 - (2 * q - 1) ** 2) / (8 * q * far)
            plus += term
            minus += (-1) ** q * term
        # the exp(-2z) part of I_n matters near the imaginary axis (lossless dielectric)
        i[row, large] = (minus + 1j * (-1) ** order * np.exp(-2.0 * far) * plus) / np.sqrt(2.0 * np.pi * far)
        k[row, large] = np.sqrt(np.pi / (2.0 * far)) * plus
    return i, k


def _taylor_solutions(m: int, x_sq: np.ndarray, log_step: float):
    """Basis solutions across a step, from the power series in tau = ln(r / r_outer).

    ``y'' = (m^2 + x_sq exp(2 tau)) y`` is the radial equation of eqs. (4), (5), with
    x_sq = (nu r_outer)^2. ``f`` starts at tau = 0 with (y, y') = (1, 0) and ``g`` with (0, 1).
    Returns ``f, g, f', g', p, q`` at tau = -log_step, where ``p = (f' - m^2 g) / x_sq`` and
    ``q = (f - g') / x_sq``. Both differences vanish at x_sq = 0, so they are taken from the
    split ``y = y0 + x_sq z`` (y0 solves the x_sq = 0 equation) instead of being subtracted.
    """
    tau = -log_step
    y0 = np.zeros((_TAYLOR_TERMS, 2, 1))  # series terms (not coefficients) of y0 for f and g
    y0[0, 0] = 1.0
    y0[1, 1] = tau
    z = np.zeros((_TAYLOR_TERMS, 2, x_sq.size), dtype=complex)
    y = np.zeros_like(z)
    y[:2] = y0[:2]
    exp_terms = np.cumprod(np.r_[1.0, 2.0 * tau / np.arange(1, _TAYLOR_TERMS)])  # series of exp(2 tau)
    for n in range(_TAYLOR_TERMS - 2):
        factor = tau**2 / ((n + 2) * (n + 1))
        y0[n + 2] = factor * m**2 * y0[n]
        z[n + 2] = factor * (m**2 * z[n] + np.tensordot(exp_terms[: n + 1], y[n::-1], axes=1))
        y[n + 2] = y0[n + 2] + x_sq * z[n + 2]
    order = np.arange(_TAYLOR_TERMS)
    f, g = y.sum(axis=0)
    df, dg = np.tensordot(order, y, axes=1) / tau
    zf, zg = z.sum(axis=0)
    dzf, dzg = np.tensordot(order, z, axes=1) / tau
    return f, g, df, dg, dzf - m**2 * zg, zf - dzg


def _bessel_solutions(m: int, x_in: np.ndarray, x_out: np.ndarray, dx: np.ndarray):
    """The same six quantities from Bessel functions, all times ``exp(-dx)`` (dx = x_out - x_in)."""

    def functions(x):
        i, k = _scaled_bessel(m, x)
        return i[1], 0.5 * (i[0] + i[2]), k[1], -0.5 * (k[0] + k[2])  # I, I', K, K'

    i_in, di_in, k_in, dk_in = functions(x_in)
    i_out, di_out, k_out, dk_out = functions(x_out)
    decay = np.exp(-2.0 * dx)
    f = x_out * (di_out * k_in - dk_out * i_in * decay)
    g = k_out * i_in * decay - i_out * k_in
    df = x_in * x_out * (di_out * dk_in - dk_out * di_in * decay)
    dg = x_in * (k_out * di_in * decay - i_out * dk_in)
    return f, g, df, dg, (df - m**2 * g) / x_out**2, (f - dg) / x_out**2


def _matrix(a11, a12, a21, a22) -> np.ndarray:
    """Stack four per-frequency entries into an array of 2x2 matrices."""
    a11, a12, a21, a22 = np.broadcast_arrays(a11, a12, a21, a22)
    return np.stack([np.stack([a11, a12], axis=-1), np.stack([a21, a22], axis=-1)], axis=-2)


def _det(a):
    return a[:, 0, 0] * a[:, 1, 1] - a[:, 0, 1] * a[:, 1, 0]


def _adjugate(a):
    return _matrix(a[:, 1, 1], -a[:, 0, 1], -a[:, 1, 0], a[:, 0, 0])


def _trace(a):
    return a[:, 0, 0] + a[:, 1, 1]


def _cross_step(m, state, k, beta, eps1, nu_hat_sq, nu_hat, r_in, width):
    """``(Y, det Y)`` at ``r_in`` from the pair at ``r_in + width``, both inside one layer.

    With the fields at ``r_in`` written as ``e_in = (uu + uw Y) e`` and
    ``(r k^2 w)_in = (wu + ww Y) e``, the new matrix is ``(wu + ww Y) (uu + uw Y)^-1``. Next to a
    vacuum-like region det Y is smaller than the products of its entries by about 1/gamma^2, so it
    is carried separately and no product of two entries of Y is ever formed: for 2x2 matrices
    ``det(a + b Y) = det a + tr(adj(a) b Y) + det b det Y``, and the numerator
    ``(wu + ww Y) adj(uu + uw Y)`` is likewise linear in Y and det Y.
    """
    r_out = r_in + width
    log_step = math.log1p(width / r_in)
    x_out = k * nu_hat * r_out
    series = (np.abs(x_out) <= 1.0) | (np.abs(x_out) * log_step <= _MAX_LOG_STEP)
    values = np.empty((6, k.size), dtype=complex)
    if series.any():
        values[:, series] = _taylor_solutions(m, x_out[series] ** 2, log_step)
    if not series.all():
        rest = ~series
        k_nu = k[rest] * nu_hat[rest]
        values[:, rest] = _bessel_solutions(m, k_nu * r_in, x_out[rest], k_nu * width)
    f, g, df, dg, p, q = values  # a common factor on all six leaves Y unchanged
    phi, chi = (k * r_out) ** 2 * p, (k * r_out) ** 2 * q  # (f' - m^2 g) and (f - g') over nu_hat^2

    inv_e, inv_g = 1.0 / (beta * eps1), 1.0 / beta
    # transfer blocks of (e, g) and r k^2 (w_e, w_g) across the step, from eqs. (9) and (11)
    uu = _matrix(f, -m * g * inv_e, -m * g * inv_g, f)
    uw = _matrix(nu_hat_sq * g * inv_e, 0.0, 0.0, nu_hat_sq * g * inv_g)
    wu = _matrix((phi - df) * inv_g, m * chi, m * chi, (phi - df) * inv_e)
    ww = _matrix(dg, m * g * inv_g, m * g * inv_e, dg)

    y, det_y = state
    den = _det(uu) + _trace(_adjugate(uu) @ uw @ y) + _det(uw) * det_y
    det_num = _det(wu) + _trace(_adjugate(wu) @ ww @ y) + _det(ww) * det_y
    num = (wu @ _adjugate(uu) + wu @ _adjugate(y) @ _adjugate(uw) + ww @ y @ _adjugate(uu)
           + det_y[:, None, None] * (ww @ _adjugate(uw)))
    return num / den[:, None, None], det_num / den


def _wall_admittance(m: int, materials, k, gamma: float, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """``(Y, det Y)`` on the inner surface of the pipe wall."""
    omega = k * beta * C_LIGHT
    # unbounded layer: only K_m survives (C_Ie = C_Ig = 0, eq. 12)
    radius, _, sigma, tau, epsb = materials[-1]
    eps1, nu_hat_sq, nu_hat = _layer_medium(omega, gamma, beta, sigma, tau, epsb)
    floor = _THRESHOLD_GUARD / gamma**2  # measured against the vacuum's nu_hat^2 = 1 / gamma^2
    tiny = np.abs(nu_hat_sq) < floor
    nu_hat_sq = np.where(tiny, floor, nu_hat_sq)
    nu_hat = np.where(tiny, math.sqrt(floor), nu_hat)
    x = k * nu_hat * radius
    _, bessel_k = _scaled_bessel(m, x)
    shifted = -x * bessel_k[0] / bessel_k[1]  # x K_m'(x) / K_m(x) + m for m = 0, 1, without cancellation
    log_derivative = shifted - m
    diagonal = beta * log_derivative / nu_hat_sq
    y = _matrix(diagonal * eps1, m / nu_hat_sq, m / nu_hat_sq, diagonal)
    # det Y = (beta^2 eps1 L^2 - m^2) / nu_hat^4 with beta^2 eps1 = 1 - nu_hat^2
    det_y = ((log_derivative - m) * shifted / nu_hat_sq - log_derivative**2) / nu_hat_sq
    state = (y, det_y)

    for radius, thickness, sigma, tau, epsb in reversed(materials[:-1]):
        if thickness == 0.0:
            continue
        eps1, nu_hat_sq, nu_hat = _layer_medium(omega, gamma, beta, sigma, tau, epsb)
        steps = max(1, math.ceil(math.log1p(thickness / radius) / _MAX_LOG_STEP))
        ratio = math.log1p(thickness / radius) / steps
        for step in reversed(range(steps)):
            r_in = radius * math.exp(step * ratio)
            width = thickness if steps == 1 else r_in * math.expm1(ratio)
            state = _cross_step(m, state, k, beta, eps1, nu_hat_sq, nu_hat, r_in, width)
    return state


def _alpha_tm(m: int, chamber: RoundChamber, k, gamma: float, beta: float) -> np.ndarray:
    """alpha_TM(m) of eq. (14): the wall term C_Ie^(1) = -alpha_TM C_Ke^(1) in the vacuum."""
    y, det_y = _wall_admittance(m, _materials(chamber), k, gamma, beta)
    y11, y12, y21, y22 = y[:, 0, 0], y[:, 0, 1], y[:, 1, 0], y[:, 1, 1]

    x = k * chamber.radius_m / gamma
    bessel_i, bessel_k = _scaled_bessel(m, x)
    i, i_next, k_m = bessel_i[1], bessel_i[2], bessel_k[1]
    excess = x * i_next / i  # x I_m'/I_m - m, without cancellation
    log_derivative = m + excess

    # In the vacuum r (e, g)' = L (e, g) with L = (Y / gamma^2 - m [[0, 1], [1, 0]]) / beta, and
    # matching to the source field gives alpha_TM = K_m/I_m + [(L - x I_m'/I_m)^-1]_11 / I_m^2, the
    # first term being the perfectly conducting wall (indirect space charge). det(L - x I_m'/I_m)
    # is expanded by hand so that the O(1) terms which cancel down to 1/gamma^2 never appear.
    l11, l22 = y11 / (beta * gamma**2), y22 / (beta * gamma**2)
    scale = 1.0 / (beta * gamma) ** 2
    det = (det_y / (beta * gamma**2) ** 2 - log_derivative * (l11 + l22) + excess * (2 * m + excess)
           + scale * (-(m**2) + m * (y12 + y21)))
    inverse_11 = (l22 - log_derivative) / det
    return np.exp(-2.0 * x) * (k_m / i + inverse_11 / i**2)


def estimate_max_bessel_argument(chamber: RoundChamber, freq_Hz: np.ndarray, gamma: float) -> float:
    """Largest ``|nu r|`` over frequencies and layers.

    ``r`` is the outer radius of a layer, and the inner radius of the unbounded last layer. Layers of
    zero thickness are left out.
    """
    gamma = float(gamma)
    _, k, beta = _kinematics(freq_Hz, gamma)
    materials = _materials(chamber)
    largest = 0.0
    for number, (radius, thickness, sigma, tau, epsb) in enumerate(materials):
        if thickness == 0.0 and number < len(materials) - 1:
            continue  # the solver skips it too
        _, _, nu_hat = _layer_medium(k * beta * C_LIGHT, gamma, beta, sigma, tau, epsb)
        largest = max(largest, float(np.max(np.abs(k * nu_hat) * (radius + thickness), initial=0.0)))
    return largest


def check_conditioning(chamber: RoundChamber, freq_Hz: np.ndarray, gamma: float, warn_factor: float = 1.0) -> None:
    """Warn (``RuntimeWarning``) if ``|nu r|`` exceeds ``warn_factor * VALIDATED_MAX_ARGUMENT``."""
    _warn_if_beyond(chamber, freq_Hz, gamma, warn_factor, stacklevel=3)


def _warn_if_beyond(chamber: RoundChamber, freq_Hz, gamma: float, warn_factor: float, stacklevel: int) -> None:
    """``check_conditioning``; ``stacklevel`` makes the warning name the line of the public call."""
    argument = estimate_max_bessel_argument(chamber, freq_Hz, gamma)
    limit = warn_factor * VALIDATED_MAX_ARGUMENT
    if argument > limit:
        warnings.warn(
            f"Largest Bessel argument |nu r| = {argument:.3g} of chamber '{chamber.name}' exceeds {limit:.3g}; "
            f"the accuracy of the multilayer solver is only claimed up to {VALIDATED_MAX_ARGUMENT:.3g}.",
            RuntimeWarning,
            stacklevel=stacklevel,
        )


def _evaluate(m: int, chamber: RoundChamber, freq_Hz, gamma: float, check: bool) -> Impedance:
    """Eq. (19) (m = 0) or eq. (20) / a1 (m = 1), with Z(-f) = (-1)^m conj Z(f) and nan at f = 0."""
    gamma = float(gamma)
    freq = np.array(freq_Hz, dtype=float).ravel()  # a copy: the result must not follow the caller's array
    nonzero = np.abs(freq) > 0.0
    magnitude, k, beta = _kinematics(freq, gamma)
    if check:
        _warn_if_beyond(chamber, magnitude, gamma, 1.0, stacklevel=4)
    alpha = np.concatenate([
        _alpha_tm(m, chamber, k[start:start + _CHUNK], gamma, beta) for start in range(0, max(k.size, 1), _CHUNK)
    ])
    if m == 0:
        z = 1j * chamber.length_m * MU0 * 2.0 * np.pi * magnitude * alpha / (2.0 * np.pi * (beta * gamma) ** 2)
    else:
        z = 1j * chamber.length_m * Z0 * k**2 * alpha / (4.0 * np.pi * beta * gamma**4)
    values = np.full(freq.shape, complex(np.nan, np.nan))
    values[nonzero] = np.where(freq[nonzero] < 0.0, (-1) ** m * z.conj(), z)
    return Impedance(freq, values.real.copy(), values.imag.copy())


def round_chamber_impedance(chamber: RoundChamber, freq_Hz: np.ndarray, gamma: float, check: bool = True) -> Impedance:
    """Longitudinal wall impedance in ohm for ``chamber.length_m``, eq. (19).

    Wall impedance is the total minus the direct space charge, so it includes the indirect space
    charge. ``Z(-f) = conj Z(f)``; the result at f = 0 is nan. The arrays returned are one-dimensional.
    """
    return _evaluate(0, chamber, freq_Hz, gamma, check)


def round_chamber_dipole_impedance(
    chamber: RoundChamber, freq_Hz: np.ndarray, gamma: float, check: bool = True,
) -> Impedance:
    """Transverse dipolar wall impedance in ohm per metre of source offset, eq. (20) divided by a1.

    The transverse impedance is that of eq. (16), ``(j / Q) int (E_x - v B_y) exp(jks) ds``, without
    the factor 1 / beta that some other conventions include. ``Z(-f) = -conj Z(f)``; nan at f = 0.
    """
    return _evaluate(1, chamber, freq_Hz, gamma, check)


__all__ = [
    "VALIDATED_MAX_ARGUMENT",
    "check_conditioning",
    "estimate_max_bessel_argument",
    "round_chamber_dipole_impedance",
    "round_chamber_impedance",
]
