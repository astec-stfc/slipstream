"""A displaced or rolled bend against the same magnet followed in the lab frame.

The reference is a hard-edge sector dipole: a uniform field between two planes, a circle inside it and straight lines
outside. The magnet is moved as a rigid body (offset ``DX``, ``DY``, then roll ``TILT`` about the entrance axis) and the
particle is followed through the moved field region to the nominal exit plane. Nothing in it comes from ``elements.py``.
``TILT`` also turns the downstream frame, as in elegant, so the exit axes are those of the rolled bend.
"""
import math

import numpy as np
import pytest
import torch
from scipy.optimize import brentq

from slipstream.constants import ELECTRON_MASS_EV
from slipstream.tracking.native.elements import track_element

BG0 = 100.0e6 / ELECTRON_MASS_EV  # 100 MeV/c
BETA0 = BG0 / math.hypot(1.0, BG0)
ENERGY_EV = math.hypot(1.0, BG0) * ELECTRON_MASS_EV
LENGTH_M = 0.5

# x, x', y, y', delta of four particles
BEAM = [
    (0.0, 0.0, 0.0, 0.0, 0.0),
    (1e-3, 0.0, 0.0, 0.0, 0.0),
    (0.0, 1e-4, 5e-4, -2e-4, 1e-3),
    (-5e-4, 1e-4, 3e-4, -2e-4, -2e-3),
]
ALIGNMENTS = {
    "DX": (1e-3, 0.0, 0.0),
    "DY": (0.0, -5e-4, 0.0),
    "TILT": (0.0, 0.0, 0.3),
    "DX and TILT": (1e-3, 0.0, 0.3),
    "all three": (1e-3, -5e-4, 0.02),
    "DY of a vertical bend": (0.0, 5e-4, math.pi / 2),
}


def lab_frame(x, xp, y, yp, delta, angle, dx, dy, tilt):
    """Exit ``(x, x', y, y', path)`` downstream of the (rolled) bend, from the entrance plane to the exit plane.

    A positive ``angle`` turns the beam towards -x, as in elegant."""
    side = -math.copysign(1.0, angle)  # the side of x that the beam turns to
    theta = abs(angle)
    rho0 = LENGTH_M / theta
    rho = rho0 * (1.0 + delta)  # radius of the circle: p / (q B)
    c, s = math.cos(tilt), math.sin(tilt)
    roll = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])  # local = roll.T @ (lab - offset)
    offset = np.array([dx, dy, 0.0])
    nz = 1.0 / math.sqrt(1.0 + xp**2 + yp**2)
    r = roll.T @ (np.array([x, y, 0.0]) - offset)
    n = roll.T @ np.array([xp * nz, yp * nz, nz])
    horizontal, heading = math.hypot(n[0], n[2]), math.atan2(n[0], n[2])

    def follow(path):
        """Position and direction after ``path`` along the helix: the horizontal heading turns by ``path / rho``."""
        a = heading + side * path / rho
        position = np.array([
            r[0] + side * horizontal * rho * (math.cos(heading) - math.cos(a)),
            r[1] + n[1] * path,
            r[2] + side * horizontal * rho * (math.sin(a) - math.sin(heading)),
        ])
        return position, np.array([horizontal * math.sin(a), n[1], horizontal * math.cos(a)])

    leave = np.array([side * math.sin(theta), 0.0, math.cos(theta)])  # the exit plane of the magnet, in its own frame
    point = np.array([side * rho0 * (1.0 - math.cos(theta)), 0.0, rho0 * math.sin(theta)])
    inside = brentq(lambda path: (follow(path)[0] - point) @ leave, 0.0, 2.0 * LENGTH_M)
    r_out, n_out = (roll @ v for v in follow(inside))
    r_out = r_out + offset
    # the downstream frame: the exit axes of the rolled bend, turned back by the roll about the exit direction
    axes = roll @ np.column_stack([[math.cos(theta), 0.0, -side * math.sin(theta)], [0.0, 1.0, 0.0], leave])
    ex, ey, ez = axes[:, 0], axes[:, 1], axes[:, 2]
    ex, ey = c * ex - s * ey, s * ex + c * ey
    nominal = roll @ point
    drift = (nominal - r_out) @ ez / (n_out @ ez)
    r_f = r_out + drift * n_out
    slope = n_out @ ez
    return ((r_f - nominal) @ ex, (n_out @ ex) / slope, (r_f - nominal) @ ey, (n_out @ ey) / slope, inside + drift)


def tracked(x, xp, y, yp, delta, angle, dx, dy, tilt):
    """The same particle through ``track_element``: ``(x, x', y, y', tau)``."""
    nz = (1.0 + delta) / math.sqrt(1.0 + xp**2 + yp**2)
    state = torch.tensor([[x, xp * nz, y, yp * nz, 0.0, delta]], dtype=torch.float64)
    out = track_element(
        state, LENGTH_M, angle, 0.0, 0.0, 0.0, 0.0, ENERGY_EV, ELECTRON_MASS_EV, n_kicks=100,
        dx=dx, dy=dy, tilt=tilt, hgap=0.0, fint=0.0,
    )[0].tolist()
    ps = math.sqrt((1.0 + out[5]) ** 2 - out[1] ** 2 - out[3] ** 2)
    return out[0], out[1] / ps, out[2], out[3] / ps, out[4]


@pytest.mark.parametrize("angle", [0.1, -0.4])
def test_an_aligned_bend_agrees_with_the_lab_frame_reference(angle):
    """Without errors the reference and the map are the same sector dipole: it tests the reference itself."""
    for p in BEAM:
        got, want = tracked(*p, angle, 0.0, 0.0, 0.0), lab_frame(*p, angle, 0.0, 0.0, 0.0)
        assert got[:4] == pytest.approx(want[:4], abs=1e-9)


@pytest.mark.parametrize("angle", [0.1, -0.4])
@pytest.mark.parametrize("name", list(ALIGNMENTS))
def test_a_displaced_bend_leaves_where_the_rigid_body_geometry_says(name, angle):
    """The exit frame of a displaced bend is turned by the bend angle: only part of an offset in the bend plane shows
    in ``x``, and the particle then drifts to the exit plane. Before the fix ``x`` was off by about
    ``DX * angle**2 / 2``."""
    dx, dy, tilt = ALIGNMENTS[name]
    for p in BEAM:
        got, want = tracked(*p, angle, dx, dy, tilt), lab_frame(*p, angle, dx, dy, tilt)
        assert got[:4] == pytest.approx(want[:4], abs=1e-9)


@pytest.mark.parametrize("angle", [0.1, -0.4])
def test_moving_a_bend_does_not_change_the_time_of_flight_to_first_order(angle):
    """The path between the nominal planes changes by about ``dx**2 * angle**2``, not by ``dx * sin(angle)``."""
    p = BEAM[0]
    still = tracked(*p, angle, 0.0, 0.0, 0.0)[4]
    moved = tracked(*p, angle, 1e-3, 0.0, 0.0)[4]
    path_change = lab_frame(*p, angle, 1e-3, 0.0, 0.0)[4] - lab_frame(*p, angle, 0.0, 0.0, 0.0)[4]
    assert (moved - still) * BETA0 == pytest.approx(path_change, abs=1e-9)
    assert abs(moved - still) < 1e-8  # it was 1e-3 * sin(angle), about 1e-4 m


@pytest.mark.parametrize("angle", [0.1, -0.4])
@pytest.mark.parametrize("name", list(ALIGNMENTS))
def test_the_time_of_flight_change_is_the_path_change_of_the_rigid_body_geometry(name, angle):
    """For every particle, off axis and off momentum too: the change that the alignment makes to the time of flight is the
    change of the lab-frame path divided by the particle's own velocity."""
    dx, dy, tilt = ALIGNMENTS[name]
    for p in BEAM:
        p_over_mc = (1.0 + p[4]) * BG0
        beta = p_over_mc / math.hypot(1.0, p_over_mc)
        moved = tracked(*p, angle, dx, dy, tilt)[4] - tracked(*p, angle, 0.0, 0.0, 0.0)[4]
        path_change = lab_frame(*p, angle, dx, dy, tilt)[4] - lab_frame(*p, angle, 0.0, 0.0, 0.0)[4]
        assert moved * beta == pytest.approx(path_change, abs=1e-9)
