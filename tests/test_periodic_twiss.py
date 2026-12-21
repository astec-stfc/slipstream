"""``periodic_twiss_table`` includes tilt and multipole terms (#104), checked against closed-form matrices, the x-y symmetry of a 90 degree
roll, the rotation of a ring rolled as a whole, and the dispersion of the tracked closed orbit. Also a phase advance above 180 degrees (#115)."""
import math
import warnings

import numpy as np
import pytest
import torch

from slipstream.analysis import nonlinear as nl
from slipstream.tracking.native.lattice_import import ElementSpec as E
from slipstream.tracking.native.ring import RingMap
from slipstream.tracking.native.optics import periodic_twiss_table

ENERGY_EV, MC2_EV = 3e9, 510998.95


def table(specs):
    return periodic_twiss_table(specs, ENERGY_EV, MC2_EV)


def quad_matrix(k, length):
    """Thick quadrupole block of one plane, ``k > 0`` focusing."""
    if k == 0:
        return np.array([[1.0, length], [0.0, 1.0]])
    w = math.sqrt(abs(k))
    c, s = (math.cos(w * length), math.sin(w * length)) if k > 0 else (math.cosh(w * length), math.sinh(w * length))
    return np.array([[c, s / w], [-math.copysign(w, k) * s, c]])


def closed_form(blocks):
    """Tune and entrance beta of one plane from the product of its 2x2 element blocks."""
    M = np.eye(2)
    for B in blocks:
        M = B @ M
    cos_mu = np.trace(M) / 2
    sin_mu = math.copysign(math.sqrt(1 - cos_mu**2), M[0, 1])
    return math.atan2(sin_mu, cos_mu) / (2 * math.pi) % 1, M[0, 1] / sin_mu


REST = [E("D", "drift", 1.0), E("QD", "quad", 0.2, k1=-1.5), E("D", "drift", 1.0)]
QF = 1.5


@pytest.mark.parametrize("first", [
    E("QF", "quad", 0.2, k1=QF),
    E("QF", "multipole", 0.2, multipoles=((1, QF),)),  # an order-1 MULT is a quadrupole
    E("QF", "quad", 0.2, k1=-QF, tilt=math.pi / 2),  # rolled by 90 degrees it focuses x as -k does y
])
def test_a_multipole_or_rolled_quadrupole_gives_the_closed_form_optics(first):
    t, qx, qy = table([first, *REST])
    blocks = [(quad_matrix(QF, 0.2), quad_matrix(-QF, 0.2)), (quad_matrix(0, 1.0),) * 2, (quad_matrix(-1.5, 0.2), quad_matrix(1.5, 0.2)),
              (quad_matrix(0, 1.0),) * 2]
    for plane, (tune, beta) in enumerate(closed_form([b[plane] for b in blocks]) for plane in (0, 1)):
        assert (qx, qy)[plane] == pytest.approx(tune, rel=1e-6)
        assert (t.beta_x_m[0], t.beta_y_m[0])[plane] == pytest.approx(beta, rel=1e-6)


def test_quadrupoles_rolled_by_90_degrees_are_not_upright_ones():
    upright = table([E("QF", "quad", 0.2, k1=QF), *REST])[0]
    rolled = table([E("QF", "quad", 0.2, k1=QF, tilt=math.pi / 2), E("D", "drift", 1.0), E("QD", "quad", 0.2, k1=-1.5, tilt=math.pi / 2),
                    E("D", "drift", 1.0)])[0]
    assert abs(rolled.beta_x_m[0] - upright.beta_x_m[0]) > 1.0  # equal before the fix, which dropped the roll
    assert rolled.beta_x_m[0] == pytest.approx(upright.beta_y_m[0], rel=1e-8)


def ring(roll=0.0):
    """Four cells of a bend, a focusing and a defocusing quadrupole; ``roll`` turns every magnet."""
    cell = [E("QF", "quad", 0.2, k1=1.2, tilt=roll), E("D1", "drift", 0.6), E("B", "bend", 1.0, angle=math.pi / 4, tilt=roll),
            E("D2", "drift", 0.6), E("QD", "quad", 0.2, k1=-1.0, tilt=roll), E("D3", "drift", 0.6),
            E("B2", "bend", 1.0, angle=math.pi / 4, tilt=roll), E("D4", "drift", 0.6)]
    return cell * 4


def test_a_ring_rolled_by_90_degrees_is_the_ring_with_x_and_y_swapped():
    plain, qx, qy = table(ring())
    rolled, rqx, rqy = table(ring(math.pi / 2))
    assert plain.D_x_m.max() > 0.1 and np.abs(plain.D_y_m).max() == 0.0
    assert (rqx, rqy) == pytest.approx((qy, qx), rel=1e-8)
    np.testing.assert_allclose(rolled.beta_x_m, plain.beta_y_m, rtol=1e-8)
    np.testing.assert_allclose(rolled.beta_y_m, plain.beta_x_m, rtol=1e-8)
    np.testing.assert_allclose(rolled.alpha_x, plain.alpha_y, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(rolled.D_y_m, plain.D_x_m, rtol=1e-8, atol=1e-12)  # a vertical bend disperses in y
    np.testing.assert_allclose(rolled.Dp_y, plain.Dp_x, rtol=1e-8, atol=1e-12)
    assert np.abs(rolled.D_x_m).max() == pytest.approx(0.0, abs=1e-12)


def test_a_ring_rolled_as_a_whole_is_the_plain_ring_rotated_about_the_axis():
    """Rolling every magnet by ``theta`` conjugates each element matrix with the rotation of ``(x, y)``, so the dispersion vector of the
    coupled map turns with it: ``D_x = cos(theta) D``, ``D_y = sin(theta) D``, to first order in ``theta`` (a vertical dispersion from the roll)."""
    plain = table(ring())[0]
    for roll in (5e-4, 1e-3):
        with pytest.warns(UserWarning, match="ignores x-y coupling"):
            rolled = table(ring(roll))[0]
        np.testing.assert_allclose(rolled.D_y_m, math.sin(roll) * plain.D_x_m, rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(rolled.D_x_m, math.cos(roll) * plain.D_x_m, rtol=1e-6)
        np.testing.assert_allclose(rolled.Dp_y, math.sin(roll) * plain.Dp_x, rtol=1e-6, atol=1e-12)


def test_dispersion_of_a_rolled_ring_matches_the_tracked_closed_orbit():
    with pytest.warns(UserWarning, match="ignores x-y coupling"):
        t = table(ring(1e-3))[0]
    tracked = RingMap(ring(1e-3), ENERGY_EV, n_kicks=16, n_kicks_bend=64, integration_order=4, device="cpu", dtype=torch.float64)
    h = 1e-6
    up, down = nl.closed_orbit(tracked, h), nl.closed_orbit(tracked, -h)
    assert t.D_x_m[0] == pytest.approx(float((up[0] - down[0]) / (2 * h)), rel=1e-6)
    assert t.D_y_m[0] == pytest.approx(float((up[2] - down[2]) / (2 * h)), rel=1e-6)


def test_beta_changes_at_second_order_in_a_small_roll():
    plain = table(ring())[0]
    errors = []
    for roll in (5e-4, 1e-3):
        with pytest.warns(UserWarning, match="ignores x-y coupling"):
            rolled = table(ring(roll))[0]
        errors.append(np.abs(rolled.beta_x_m / plain.beta_x_m - 1).max())
    assert errors[0] < 1e-5
    assert errors[1] / errors[0] == pytest.approx(4.0, rel=0.2)  # doubling the roll quadruples the neglected effect


def test_exact_right_angle_and_zero_rolls_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table(ring())
        table(ring(math.pi / 2))
        table(ring(1.5708))  # a right angle as lattice files write it


@pytest.mark.parametrize("spec", [
    E("SK", "quad", 0.2, k1=0.5, tilt=math.pi / 4),
    E("SK", "multipole", 0.2, skew_multipoles=((1, 0.5),)),
])
def test_strong_coupling_is_refused(spec):
    with pytest.raises(NotImplementedError, match="couples x and y"):
        table([spec, *ring()])


def test_a_plane_that_is_not_stable_is_reported_as_such():
    with pytest.raises(ValueError, match="plane is not stable"):
        table([E("Q", "quad", 0.2, k1=-5.0), E("D", "drift", 5.0)])


def test_skew_elements_that_cancel_over_one_turn_are_still_refused():
    """Two opposite thin skew quadrupoles in a row make an identity: the one-turn matrix is uncoupled, the transport between them is not."""
    pair = [E("SK", "multipole", 0.0, integrated_multipoles=((1, 0.5),), tilt=math.pi / 4),
            E("SK2", "multipole", 0.0, integrated_multipoles=((1, -0.5),), tilt=math.pi / 4)]
    with pytest.raises(NotImplementedError, match="couples x and y"):
        table(pair + ring())


def test_a_right_angle_written_to_four_decimals_is_exact_in_a_long_ring():
    """The leftover roll of 3.7e-6 rad on every magnet would add up to coupling over the ring."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = table(ring(1.5708) * 6)[0]
    assert np.abs(t.D_x_m).max() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("k", [2.0, 3.0, 4.0])  # one-turn phase advance of 130, 200 and 270 degrees in x
def test_a_phase_advance_above_180_degrees_gives_positive_beta_and_the_true_tune(k):
    """#115: the tune was folded to ``1 - Q`` and beta took the sign of ``M12``."""
    cell = [E("QF", "quad", 0.2, k1=k), E("D", "drift", 1.0), E("QD", "quad", 0.2, k1=-k), E("D", "drift", 1.0)]
    t, qx, qy = table(cell * 5)
    blocks = [(quad_matrix(k, 0.2), quad_matrix(-k, 0.2)), (quad_matrix(0, 1.0),) * 2, (quad_matrix(-k, 0.2), quad_matrix(k, 0.2)),
              (quad_matrix(0, 1.0),) * 2]
    tune, beta = closed_form([b[0] for b in blocks] * 5)
    assert qx == pytest.approx(tune, rel=1e-6) and t.beta_x_m[0] == pytest.approx(beta, rel=1e-6) and beta > 0
    assert qy == pytest.approx(closed_form([b[1] for b in blocks] * 5)[0], rel=1e-6) and t.beta_y_m[0] > 0
