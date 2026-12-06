"""The transverse wake against closed forms: the table from an impedance (shape and causality) and the sign of the kick."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from slipstream.constants import C_LIGHT
from slipstream.lattice.lattice import Lattice
from slipstream.lattice.optics import TransverseOptics
from slipstream.tracking.native.lattice_import import ElementSpec
from slipstream.tracking.native.linac import LinacTracker
from slipstream.tracking.native.tracker import NativeTracker
from slipstream.wakefields.chambers import RoundChamber
from slipstream.wakefields.impedance import Impedance
from slipstream.wakefields.multilayer.round import round_chamber_dipole_impedance
from slipstream.wakefields.shortrange import ShortRangeWake
from slipstream.wakefields.transverse import TransverseWake

Z0 = 376.730313668


@pytest.mark.parametrize("elegant_convention", [False, True])
def test_resonator_wake_from_impedance_matches_the_closed_form(elegant_convention):
    """Z = (wr/w) Rs / (1 + jQ (w/wr - wr/w)) has W(t) = wr^2 Rs / (Q wb) exp(-a t) sin(wb t) behind the source, nothing ahead.
    elegant's ``ZTRANSVERSE`` takes ``-jZ`` for the same resonator (its ``BROAD_BAND`` formula)."""
    f_r, q, r_s, sigma_m, dt = 100e9, 2.0, 1.0e6, 30e-6, 2e-15
    w_r = 2 * np.pi * f_r
    f = np.linspace(0.0, 4e13, 400001)
    w = 2 * np.pi * f
    z = np.full(len(f), 1j * r_s / q)  # the limit at w = 0
    z[1:] = (w_r / w[1:]) * r_s / (1 + 1j * q * (w[1:] / w_r - w_r / w[1:]))
    if elegant_convention:
        z = -1j * z
    wake = TransverseWake.from_impedance(Impedance(f, z.real, z.imag), sigma_m, dt=dt, elegant_convention=elegant_convention)

    a = w_r / (2 * q)
    w_b = math.sqrt(w_r**2 - a**2)
    t = wake.t_s
    point = np.where(t >= 0, w_r**2 * r_s / (q * w_b) * np.exp(-a * t.clip(0)) * np.sin(w_b * t.clip(0)), 0.0)
    sigma_t = sigma_m / C_LIGHT
    tg = np.arange(-int(8 * sigma_t / dt), int(8 * sigma_t / dt) + 1) * dt
    probe = np.exp(-0.5 * (tg / sigma_t) ** 2)
    exact = np.convolve(point, probe / probe.sum(), mode="same")  # the table is for a Gaussian probe bunch

    window = (t > -3e-12) & (t < 20e-12)
    np.testing.assert_allclose(wake.W_V_per_C_per_m[window], exact[window], atol=1e-3 * np.abs(exact).max())


def _resistive_wall(radius_m=10e-3, rho_ohm_m=1.7e-8):
    f = np.concatenate([np.logspace(6, 9, 301)[:-1], np.linspace(1e9, 5e12, 100001)])
    chamber = RoundChamber("pipe", radius_m, 1.0, [(rho_ohm_m, 0.0, 1.0)])
    z = round_chamber_dipole_impedance(chamber, f, 1e4, check=False)
    return TransverseWake.from_impedance(z, sigma_s_m=100e-6, dt=1e-13, n_points=1 << 20)


def test_resistive_wall_wake_acts_behind_the_source_as_the_thick_wall_formula():
    """W(t) = sqrt(Z0 rho c / (pi t)) / (pi b^3) per metre for t > 0 and zero ahead of the source."""
    radius, rho = 10e-3, 1.7e-8
    wake = _resistive_wall(radius, rho)
    at = lambda t: wake.W_V_per_C_per_m[np.argmin(np.abs(wake.t_s - t))]  # noqa: E731
    for t in (5e-12, 20e-12):
        exact = math.sqrt(Z0 * rho * C_LIGHT / (math.pi * t)) / (math.pi * radius**3)
        assert at(t) == pytest.approx(exact, rel=0.03)
        assert abs(at(-t)) < 0.03 * exact


def _probed(point, t, sigma_t):
    """``point(s)`` for s > 0, zero ahead, as seen by a Gaussian probe bunch (s = u^2 removes the 1/sqrt(s) end)."""
    u = np.linspace(0.0, math.sqrt(t + 8 * sigma_t), 20001)[1:]
    pdf = np.exp(-0.5 * ((t - u**2) / sigma_t) ** 2) / (sigma_t * math.sqrt(2 * math.pi))
    return np.trapezoid(pdf * point(u**2) * 2 * u, u)


# Z = (1+j) A / sqrt(f) in the accelerator convention has W = 2 A / sqrt(t): a transverse thick wall.  Z = (1+j) sqrt(f)
# is the longitudinal one, W = -1 / (2 pi t^1.5). The default grid's 66 ps window is only a few times the times checked.
@pytest.mark.parametrize("window", [{}, dict(dt=1e-13, n_points=1 << 17)], ids=["default", "13ns"])
def test_a_diverging_transverse_impedance_leaves_no_window_offset(window):
    f = np.concatenate([[0.0], np.logspace(3, 9, 601)[:-1], np.linspace(1e9, 5e12, 100001)])
    z = (1 + 1j) / np.sqrt(f.clip(f[1]))
    sigma_m = 100e-6
    wake = TransverseWake.from_impedance(Impedance(f, z.real, z.imag), sigma_m, **window)
    for t in (1e-12, 5e-12, 20e-12):
        i = np.argmin(np.abs(wake.t_s - t))
        exact = _probed(lambda s: 2 / np.sqrt(s), wake.t_s[i], sigma_m / C_LIGHT)
        assert wake.W_V_per_C_per_m[i] == pytest.approx(exact, rel=5e-3)
        assert abs(wake.W_V_per_C_per_m[np.argmin(np.abs(wake.t_s + t))]) < 1e-2 * exact


def test_the_longitudinal_tail_does_not_wrap_around_the_window():
    f = np.linspace(0.0, 4e13, 800001)
    wake = ShortRangeWake.from_impedance(Impedance(f, np.sqrt(f), np.sqrt(f)), 10e-6)
    for t in (5e-12, 20e-12):
        i = np.argmin(np.abs(wake.t_s - t))
        assert wake.W_V_per_C[i] == pytest.approx(-1 / (2 * math.pi * wake.t_s[i] ** 1.5), rel=5e-3)


@pytest.mark.parametrize("points", [101, 1_000_001])
def test_a_table_that_ends_inside_the_low_band_adds_nothing_above_its_last_frequency(points):
    """A flat Z = 1 up to 100 MHz, far below the default grid's 122 GHz low band: W(0) = 2 * 100 MHz exactly."""
    f = np.linspace(0.0, 1e8, points)
    wake = ShortRangeWake.from_impedance(Impedance(f, np.ones_like(f), np.zeros_like(f)), 10e-6)
    assert wake.W_V_per_C[np.argmin(np.abs(wake.t_s))] == pytest.approx(2e8, rel=1e-3)


ENERGY_EV, DELAY_S, OFFSET_M, DT_S = 3.0e9, 5e-13, 1e-3, 1e-14


def _table() -> TransverseWake:
    """A positive table, zero at the source: the witness is deflected towards the side the source is on (as behind a resistive wall)."""
    t = np.arange(801) * DT_S
    wake = TransverseWake(t, 2e16 * (t / 1e-12) * np.exp(-t / 1e-12))
    wake.set_fixed_bin_window(-2e-12, 2e-12)
    return wake


def _pair(plane: int) -> torch.Tensor:
    """A driver offset in x (``plane`` 0) or y (2) and a witness ``DELAY_S`` behind it on axis."""
    particles = torch.zeros(2, 6, dtype=torch.float64)
    particles[1, 4] = DELAY_S * C_LIGHT
    particles[0, plane] = OFFSET_M
    return particles


def _expected(charge_per_particle_C: float) -> float:
    return charge_per_particle_C * OFFSET_M * 2e16 * (DELAY_S / 1e-12) * math.exp(-DELAY_S / 1e-12) / ENERGY_EV


@pytest.mark.parametrize("plane", [0, 2])
def test_linac_witness_kick_has_the_sign_and_size_of_the_driver_dipole_moment(plane):
    charge = 1e-12
    kwargs = {"transverse_wake_x" if plane == 0 else "transverse_wake_y": _table()}
    spec = ElementSpec("ELM", "rf", 1.8, frequency_Hz=2.998e9, n_kicks=1, cell_length=1.8, **kwargs)
    tracker = LinacTracker([spec], energy_eV=ENERGY_EV, dtype=torch.float64, device="cpu", always_change_p0=False, bunch_charge_C=charge)
    out, _ = tracker.track(_pair(plane))
    assert float(out[1, plane + 1]) == pytest.approx(_expected(charge / 2), rel=1e-6)
    assert abs(float(out[0, plane + 1])) < 1e-9 * _expected(charge / 2)  # nothing acts ahead of the witness


@pytest.mark.parametrize("plane", [0, 2])
def test_ring_witness_kick_has_the_sign_and_size_of_the_driver_dipole_moment(plane):
    lattice = Lattice(100.0, ENERGY_EV, 1e-3, 1e6, 5e8, 0.0, math.inf, 0.0)
    optics = TransverseOptics(beta_x_m=1.0, alpha_x=0.0, D_x_m=0.0, Q_x=0.1, Qp_x=0.0, tau_x_s=math.inf, epsx_m=0.0,
                              beta_y_m=1.0, alpha_y=0.0, D_y_m=0.0, Q_y=0.1, Qp_y=0.0, tau_y_s=math.inf, epsy_m=0.0)
    current = 1e-12 / lattice.T0_s  # 1 pC in the bunch
    kwargs = {"transverse_wake_x" if plane == 0 else "transverse_wake_y": _table()}
    tracker = NativeTracker([ElementSpec("D", "drift", 1.0)], lattice, optics=optics, device="cpu", bunch_current_A=current, **kwargs)
    out, _ = tracker.track(_pair(plane), 1)
    assert float(out[1, plane + 1]) == pytest.approx(_expected(0.5e-12), rel=1e-6)
    assert abs(float(out[0, plane + 1])) < 1e-9 * _expected(0.5e-12)
