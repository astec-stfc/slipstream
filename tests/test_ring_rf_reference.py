"""The once-per-turn RF kick of a ring (``rf="lumped"``) against its closed form.

The kick is ``(V sin(phi + omega tau) - U0) / E0``: ``U0`` is what the ring radiates per turn, so a fiducial or an RF error
moves the phase of the cavity and leaves ``U0`` alone. The reference particle of a fiducialised run nets zero, and a phase
error ``e`` moves the particle that nets zero to ``tau = -e / omega``. The ring here has no elements (a zero-length drift),
so the kick is the whole turn.
"""
import math

import pytest
import torch

from slipstream.constants import C_LIGHT
from slipstream.lattice.lattice import Lattice
from slipstream.tracking.native.errors import FiducialReference, SampledError
from slipstream.tracking.native.lattice_import import ElementSpec
from slipstream.tracking.native.tracker import NativeTracker

E0_EV, V, U0 = 1.0e8, 1.0e5, 1.0e4
FREQ_HZ = 5.0e8
OMEGA = 2.0 * math.pi * FREQ_HZ
PHI_S = math.pi - math.asin(U0 / V)  # the synchronous phase balances the loss: V sin(PHI_S) = U0
T_REF = 2.0e-11  # a fiducial arrival time, 0.063 rad of RF phase


def kick(tau_s, **kwargs):
    """The change of ``delta`` of a particle that arrives at ``tau_s`` in one turn."""
    ring = Lattice(10.0, E0_EV, 1.0e-4, V, FREQ_HZ, U0, math.inf, 0.0)
    tracker = NativeTracker([ElementSpec("D", "drift", length=0.0)], ring, dtype=torch.float64, device="cpu", **kwargs)
    state = torch.zeros(1, 6, dtype=torch.float64)
    state[0, 4] = tau_s * C_LIGHT
    return float(tracker.track(state, 1)[0][0, 5])


def expected(phase, voltage=V):
    return (voltage * math.sin(phase) - U0) / E0_EV


def fiducial(t_ref_s=T_REF):
    return FiducialReference(trajectory=torch.zeros(1, 1, 6, dtype=torch.float64), t_ref_s=t_ref_s)


def test_the_design_particle_nets_zero():
    assert kick(0.0) == pytest.approx(0.0, abs=1e-14)
    assert kick(1.0e-11) == pytest.approx(expected(PHI_S + OMEGA * 1.0e-11), rel=1e-12)


@pytest.mark.parametrize("error", [0.05, -0.1])
def test_a_phase_error_moves_the_particle_that_nets_zero_to_minus_error_over_omega(error):
    errors = [SampledError("D", 0, "PHASE", error)]
    assert kick(0.0, errors=errors) == pytest.approx(expected(PHI_S + error), rel=1e-12)  # it was zero
    assert kick(-error / OMEGA, errors=errors) == pytest.approx(0.0, abs=1e-14)


def test_a_frequency_error_changes_the_phase_a_late_particle_sees():
    errors = [SampledError("D", 0, "FREQ", 1.0e6)]
    assert kick(0.0, errors=errors) == pytest.approx(0.0, abs=1e-14)
    assert kick(1.0e-11, errors=errors) == pytest.approx(expected(PHI_S + 2.0 * math.pi * (FREQ_HZ + 1.0e6) * 1.0e-11), rel=1e-12)


def test_a_voltage_error_changes_the_energy_balance_of_the_design_particle():
    errors = [SampledError("D", 0, "VOLT", 2.0e4)]
    assert kick(0.0, errors=errors) == pytest.approx(expected(PHI_S, V + 2.0e4), rel=1e-12)  # it was zero


def test_the_particle_that_arrives_at_the_fiducial_time_nets_zero():
    # without the fix it netted V (sin(PHI_S) - sin(PHI_S - OMEGA * T_REF)) / E0 per turn
    assert kick(T_REF, fiducial=fiducial()) == pytest.approx(0.0, abs=1e-14)
    assert kick(T_REF + 1.0e-11, fiducial=fiducial()) == pytest.approx(expected(PHI_S + OMEGA * 1.0e-11), rel=1e-12)


def test_a_fiducial_and_a_phase_error_together():
    error = 0.05
    errors = [SampledError("D", 0, "PHASE", error)]
    assert kick(T_REF, fiducial=fiducial(), errors=errors) == pytest.approx(expected(PHI_S + error), rel=1e-12)
    assert kick(T_REF - error / OMEGA, fiducial=fiducial(), errors=errors) == pytest.approx(0.0, abs=1e-14)
