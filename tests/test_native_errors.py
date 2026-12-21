"""Tests for slipstream.tracking.native.errors -- see
plans/NATIVE_ERRORS_PLAN.md and tracking/native/PHYSICS.md's "Errors and
fiducialization" section.

Phase 1: ErrorSpec/SampledError sampling+application (pure math, no elegant
needed) -- distribution/absolute-vs-fractional correctness, occurrence-based
element-instance matching, RF-error resolution, and NativeTracker's own
errors=/fiducial= wiring (phi_s_eff resolution -- design-derived, not (yet)
live-elegant-validated, see NativeTracker's own docstring).
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from slipstream.lattice.lattice import Lattice
from slipstream.tracking.native import NativeTracker, parse_elegant_lattice
from slipstream.tracking.native.errors import ErrorSpec, SampledError, apply_errors, resolve_rf_errors, sample_errors
from slipstream.tracking.native.lattice_import import ElementSpec
from slipstream.tracking.native.linac import LinacTracker

DIAMOND2 = Path(__file__).resolve().parent.parent / "examples" / "diamond2booster"
BR14_SIMPLE_LTE = DIAMOND2 / "lattice" / "br14_simple.lte"
needs_lattice = pytest.mark.skipif(not BR14_SIMPLE_LTE.exists(), reason="lattice file not present")


def test_errorspec_rejects_unknown_parameter_and_distribution():
    with pytest.raises(ValueError, match="parameter"):
        ErrorSpec(name_pattern="Q*", parameter="NOT_A_PARAM", amplitude=1.0)
    with pytest.raises(ValueError, match="distribution"):
        ErrorSpec(name_pattern="Q*", parameter="K1", amplitude=1.0, distribution="not_a_distribution")


def test_sample_errors_matches_by_wildcard_and_element_type():
    specs = [
        ElementSpec("QF", "quad", length=0.5, k1=1.2, occurrence=1),
        ElementSpec("QD", "quad", length=0.5, k1=-1.1, occurrence=1),
        ElementSpec("BD", "bend", length=1.0, angle=0.1, occurrence=1),
    ]
    gen = torch.Generator()
    gen.manual_seed(0)
    sampled = sample_errors(specs, [ErrorSpec(name_pattern="Q*", parameter="K1", amplitude=1e-3)], gen)
    assert {s.name for s in sampled} == {"QF", "QD"}

    sampled2 = sample_errors(
        specs, [ErrorSpec(name_pattern="*", parameter="ANGLE", amplitude=1e-3, element_type="bend")], gen,
    )
    assert {s.name for s in sampled2} == {"BD"}


def test_sample_errors_absolute_vs_fractional():
    specs = [ElementSpec("Q", "quad", length=0.5, k1=2.0, occurrence=1)]
    gen = torch.Generator()
    gen.manual_seed(1)
    # plus_or_minus is deterministic in magnitude (exactly +-amplitude), so
    # the resolved delta's *magnitude* is exactly checkable without needing
    # to know which way the coin flip landed.
    absolute = sample_errors(specs, [ErrorSpec(name_pattern="Q", parameter="K1", amplitude=0.05, distribution="plus_or_minus")], gen)
    assert abs(absolute[0].delta) == pytest.approx(0.05)

    fractional = sample_errors(
        specs, [ErrorSpec(name_pattern="Q", parameter="K1", amplitude=0.05, distribution="plus_or_minus", fractional=True)], gen,
    )
    assert abs(fractional[0].delta) == pytest.approx(2.0 * 0.05)  # 5% of k1=2.0


def test_gaussian_draws_are_clipped_at_cutoff():
    specs = [ElementSpec("Q", "quad", length=0.5, k1=1.0, occurrence=1)]
    gen = torch.Generator()
    gen.manual_seed(2)
    sampled = sample_errors(
        specs, [ErrorSpec(name_pattern="Q", parameter="K1", amplitude=1.0, distribution="gaussian", cutoff=2.0)] * 500, gen,
    )
    assert all(abs(s.delta) <= 2.0 + 1e-12 for s in sampled)
    assert max(abs(s.delta) for s in sampled) > 1.0  # not so tight the clip never matters


def test_apply_errors_adds_to_current_value_not_replaces_it():
    """Regression: an earlier version of apply_errors set the field to the
    *sum of deltas* directly (dataclasses.replace(spec, k1=delta_sum)),
    silently discarding the element's own original value -- caught by a
    manual sanity check before this test existed. Two independent errors
    on the same parameter must also sum, not overwrite each other."""
    specs = [ElementSpec("Q", "quad", length=0.5, k1=2.0, occurrence=1)]
    sampled = [SampledError("Q", 1, "K1", 0.1), SampledError("Q", 1, "K1", 0.05)]
    out = apply_errors(specs, sampled)
    assert out[0].k1 == pytest.approx(2.0 + 0.1 + 0.05)
    assert out[0] is not specs[0]  # a new object, original untouched
    assert specs[0].k1 == 2.0


def test_apply_errors_leaves_unmatched_elements_identical():
    specs = [ElementSpec("Q", "quad", length=0.5, k1=2.0, occurrence=1), ElementSpec("D", "drift", length=1.0)]
    out = apply_errors(specs, [])
    assert out[0] is specs[0]
    assert out[1] is specs[1]


def test_apply_errors_matches_by_occurrence_not_just_name():
    """Two different instances of the same NAME (e.g. two 'BD's at
    different points in the ring) must be perturbed independently."""
    specs = [
        ElementSpec("BD", "bend", length=1.0, angle=0.1, k1=1.0, occurrence=1),
        ElementSpec("BD", "bend", length=1.0, angle=0.1, k1=1.0, occurrence=2),
    ]
    out = apply_errors(specs, [SampledError("BD", 2, "K1", 0.5)])
    assert out[0].k1 == pytest.approx(1.0)  # occurrence 1 untouched
    assert out[1].k1 == pytest.approx(1.5)  # occurrence 2 perturbed


def test_resolve_rf_errors_sums_by_parameter_and_converts_freq_to_omega():
    sampled = [
        SampledError("CAV", 1, "PHASE", 0.01),
        SampledError("CAV", 1, "PHASE", -0.002),
        SampledError("CAV", 1, "VOLT", 500.0),
        SampledError("CAV", 1, "FREQ", 100.0),
    ]
    rf = resolve_rf_errors(sampled)
    assert rf["phi_s"] == pytest.approx(0.008)
    assert rf["Vrf_V"] == pytest.approx(500.0)
    assert rf["omega_rf"] == pytest.approx(2.0 * 3.141592653589793 * 100.0)


@needs_lattice
def test_occurrence_uniquely_identifies_every_real_bd_instance():
    """End-to-end sanity on the real lattice: br14_simple.lte's real BDs
    (K1+K2 real bend, ~38 instances) must each get a distinct occurrence,
    and a name+occurrence-targeted error must hit exactly one."""
    specs = parse_elegant_lattice(BR14_SIMPLE_LTE, root_name="boost")
    bds = [s for s in specs if s.name == "BD"]
    assert len(bds) > 30
    assert sorted(s.occurrence for s in bds) == list(range(1, len(bds) + 1))

    gen = torch.Generator()
    gen.manual_seed(3)
    sampled = sample_errors(specs, [ErrorSpec(name_pattern="BD", parameter="K1", amplitude=1e-3)], gen)
    assert len(sampled) == len(bds)
    perturbed = apply_errors(specs, sampled)
    changed = [s for s, p in zip(specs, perturbed) if s.k1 != p.k1]
    assert len(changed) == len(bds)
    assert all(s.name == "BD" for s in changed)


def _drift_lattice():
    return [ElementSpec("D", "drift", length=1.0)], Lattice(
        circumference_m=10.0, E0_eV=1e9, alpha_c=1e-4, Vrf_V=1e6, f_rf_Hz=5e8, U0_eV=100.0,
        tau_z_s=math.inf, sigma_delta0=0.0,
    )


def test_native_tracker_no_errors_has_no_rf_overrides():
    specs, params = _drift_lattice()
    tracker = NativeTracker(specs, params, dtype=torch.float64, device="cpu")
    assert tracker._has_rf_overrides is False


def test_native_tracker_phase_error_shifts_phi_s_eff_exactly():
    specs, params = _drift_lattice()
    tracker = NativeTracker(
        specs, params, dtype=torch.float64, device="cpu", errors=[SampledError("D", 0, "PHASE", 0.05)],
    )
    assert tracker._has_rf_overrides is True
    assert tracker._phi_s_eff_t.item() == pytest.approx(params.phi_s + 0.05)


def test_native_tracker_fiducial_shifts_phi_s_eff_by_minus_omega_rf_t_ref():
    """phi_s_eff = phi_s - omega_rf*t_ref_s + rf_error_delta -- see
    NativeTracker's own docstring for the derivation (elegant's own
    phase-relative-to-fiducial-arrival-time convention, phase_reference.c)."""
    specs, params = _drift_lattice()
    nominal = NativeTracker(specs, params, dtype=torch.float64, device="cpu")
    particles0 = torch.zeros((1, 6), dtype=torch.float64)
    particles0[0, 5] = 0.01  # a real, non-negligible delta -> non-negligible t_ref_s
    fiducial = nominal.fiducialize(particles0)
    assert fiducial.trajectory.shape == (2, 1, 6)  # 1 drift -> [entering, exiting]
    assert fiducial.t_ref_s != 0.0

    perturbed = NativeTracker(specs, params, dtype=torch.float64, device="cpu", fiducial=fiducial)
    expected = params.phi_s - params.omega_rf * fiducial.t_ref_s
    assert perturbed._phi_s_eff_t.item() == pytest.approx(expected)



# A fiducial reference holds one arrival time per cavity.  A 5 MeV bunch with a momentum offset moves by picoseconds in a 10 m drift,
# so the arrival times at the cavities of these lines differ.  Each fiducialized cavity must show the bunch centroid its own phase_rad.

ENERGY_EV, MC2_EV, FREQ_HZ = 5.0e6, 510998.95, 3.0e9


def _cavity(name, phase_rad, voltage_V=1.0e5):
    return ElementSpec(name, "rf", 0.0, voltage_V=voltage_V, phase_rad=phase_rad, frequency_Hz=FREQ_HZ)


def _line(second="C2"):
    return [_cavity("C1", math.pi / 3), ElementSpec("D", "drift", 10.0), _cavity(second, math.pi / 4), ElementSpec("D", "drift", 5.0)]


def _centroid():
    u = torch.zeros(1, 6, dtype=torch.float64)
    u[0, 4], u[0, 5] = 1.0e-3, 0.05  # zeta [m] late, and fast enough that the arrival time changes along the line
    return u


def _delta_after(gain_eV):
    p0 = math.sqrt(ENERGY_EV**2 - MC2_EV**2)
    energy = math.sqrt((p0 * 1.05) ** 2 + MC2_EV**2) + gain_eV
    return math.sqrt(energy**2 - MC2_EV**2) / p0 - 1.0


def _linac(specs, **kwargs):
    return LinacTracker(specs, energy_eV=ENERGY_EV, mc2_eV=MC2_EV, dtype=torch.float64, device="cpu", always_change_p0=False, **kwargs)


@pytest.mark.parametrize("second", ["C2", "C1"])  # "C1": two cavities share a name and are told apart by their order
def test_every_fiducialized_cavity_shows_the_centroid_its_own_phase(second):
    specs, u = _line(second), _centroid()
    fiducial = _linac(specs).fiducialize(u)
    out, _ = _linac(specs, fiducial=fiducial).track(u)
    gain = 1.0e5 * (math.sin(math.pi / 3) + math.sin(math.pi / 4))
    assert float(out[0, 5]) == pytest.approx(_delta_after(gain), rel=1e-12)
    torch.testing.assert_close(out, fiducial.trajectory[-1], rtol=1e-12, atol=1e-15)  # the fiducial pass is that same run


def test_another_element_with_a_cavitys_name_does_not_take_its_time():
    specs, u = [ElementSpec("C1", "drift", 10.0), *_line()], _centroid()
    fiducial = _linac(specs).fiducialize(u)
    out, _ = _linac(specs, fiducial=fiducial).track(u)
    torch.testing.assert_close(out, fiducial.trajectory[-1], rtol=1e-12, atol=1e-15)
    assert float(out[0, 5]) == pytest.approx(_delta_after(1.0e5 * (math.sin(math.pi / 3) + math.sin(math.pi / 4))), rel=1e-12)


def test_a_scanned_phase_is_referred_to_the_arrival_time_of_its_own_cavity():
    specs, u = _line(), _centroid()
    tracker = _linac(specs, fiducial=_linac(specs).fiducialize(u))
    out, _ = tracker.with_settings(phase_rad={"C2": torch.tensor(0.2, dtype=torch.float64)}).track(u)
    gain = 1.0e5 * (math.sin(math.pi / 3) + math.sin(0.2))
    assert float(out[0, 5]) == pytest.approx(_delta_after(gain), rel=1e-12)


def test_a_fiducialized_deflecting_cavity_does_not_kick_the_centroid_at_zero_phase():
    specs = [ElementSpec("D", "drift", 10.0), ElementSpec("TD", "tdc", 0.0, voltage_V=1.0e5, frequency_Hz=FREQ_HZ),
             ElementSpec("D", "drift", 5.0)]
    u = _centroid()
    out, _ = _linac(specs, fiducial=_linac(specs).fiducialize(u)).track(u)
    assert float(out[0, 1]) == pytest.approx(0.0, abs=1e-15)


def test_ring_with_per_element_rf_applies_the_fiducial_to_its_cavities():
    specs, u = _line(), _centroid()
    lattice = Lattice(15.0, ENERGY_EV, 0.0, 1.0e6, FREQ_HZ, 0.0, math.inf, 0.0, rest_mass_eV=MC2_EV)
    kwargs = dict(dtype=torch.float64, device="cpu", rf="per_element")
    fiducial = NativeTracker(specs, lattice, **kwargs).fiducialize(u)
    out, _ = NativeTracker(specs, lattice, fiducial=fiducial, **kwargs).track(u, 1)
    gain = 1.0e5 * (math.sin(math.pi / 3) + math.sin(math.pi / 4))
    assert float(out[0, 5]) == pytest.approx(_delta_after(gain), rel=1e-12)


# A transverse deflecting cavity has its own phase, voltage and frequency, and an RF error on it must reach it (#107).

def _deflector(phase_rad=0.3):
    return ElementSpec("TD", "tdc", 0.0, voltage_V=1.0e6, phase_rad=phase_rad, frequency_Hz=FREQ_HZ, occurrence=1)


def test_apply_errors_reaches_a_deflecting_cavity():
    out = apply_errors([_deflector()], [SampledError("TD", 1, "PHASE", 0.01), SampledError("TD", 1, "VOLT", 2.0e3),
                                         SampledError("TD", 1, "FREQ", 1.0e4)])[0]
    assert out.phase_rad == pytest.approx(0.31) and out.voltage_V == pytest.approx(1.002e6) and out.frequency_Hz == pytest.approx(3.00001e9)


def test_a_deflector_error_stays_out_of_the_lumped_ring_rf():
    specs = [ElementSpec("CAV", "rf", 0.0, voltage_V=1.0e5, frequency_Hz=FREQ_HZ, occurrence=1), _deflector()]
    sampled = [SampledError("CAV", 1, "PHASE", 0.01), SampledError("TD", 1, "PHASE", 0.5), SampledError("TD", 1, "VOLT", 3.0e3),
               SampledError("TD", 1, "FREQ", 1.0e4), SampledError("D", 1, "PHASE", 0.2)]  # "D" is no deflector: kept, as before
    rf = resolve_rf_errors(sampled, specs)
    assert rf["phi_s"] == pytest.approx(0.21) and rf["Vrf_V"] == 0.0 and rf["omega_rf"] == 0.0
    assert resolve_rf_errors(sampled)["phi_s"] == pytest.approx(0.71)  # without specs every sample counts, as before


def _tdc_kick_px(phase_rad):
    """Kick of a thin deflector on a particle at ``tau = 0``: ``V / (p0 c) * sin(phase)``, from the cavity's own definition."""
    return 1.0e6 / (MC2_EV * math.sqrt((ENERGY_EV / MC2_EV) ** 2 - 1.0)) * math.sin(phase_rad)


def test_a_phase_error_on_a_deflector_changes_its_kick_in_the_linac_and_the_ring():
    specs = [_deflector(), ElementSpec("D", "drift", 1.0)]
    errors = sample_errors(specs, [ErrorSpec("TD", "PHASE", 0.05, distribution="plus_or_minus")])
    assert abs(errors[0].delta) == pytest.approx(0.05)
    u = torch.zeros(1, 6, dtype=torch.float64)
    expected = _tdc_kick_px(0.3 + errors[0].delta)
    assert expected != pytest.approx(_tdc_kick_px(0.3), rel=1e-3)
    out, _ = _linac(specs, errors=errors).track(u)
    assert float(out[0, 1]) == pytest.approx(expected, rel=1e-12)
    lattice = Lattice(15.0, ENERGY_EV, 0.0, 1.0e6, FREQ_HZ, 0.0, math.inf, 0.0, rest_mass_eV=MC2_EV)
    for rf in ("lumped", "per_element"):
        tracker = NativeTracker(specs, lattice, dtype=torch.float64, device="cpu", rf=rf, errors=errors)
        out, _ = tracker.track(u, 1)
        assert float(out[0, 1]) == pytest.approx(expected, rel=1e-12), rf
        assert tracker._rf_error_delta["phi_s"] == 0.0, rf  # the deflector's error did not move the ring cavity
