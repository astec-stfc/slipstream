"""Resistive-wall impedance of the multilayer round chamber.

The references are the thick-wall resistive-wall formulas (Chao; Mounet's IW2D note), the indirect space charge of
a perfectly conducting pipe, and a high-precision solution of all continuity conditions (Mounet and Metral, IPAC'10, TUPD050) as one linear system.
"""
import math
import warnings

import numpy as np
import pytest
from scipy.special import iv, kv

from slipstream.wakefields.chambers import FreqScan, RoundChamber, layer_fields
from slipstream.wakefields.multilayer.round import (
    check_conditioning, estimate_max_bessel_argument, round_chamber_dipole_impedance, round_chamber_impedance,
)

C = 299792458.0
MU0 = 1.25663706212e-6
RHO_CU = 1.7e-8  # ohm m
GAMMA = 1e4
FREQ = np.array([1e7, 1e8, 1e9, 1e10])  # skin depth well below the 10 mm pipe radius and omega b / (gamma c) << 1


def copper_pipe(radius=10e-3, length=1.0, rho=RHO_CU, layers=None):
    return RoundChamber("pipe", radius, length, layers or [(rho, 0.0, 1.0)])  # (rho, tau_ps, thickness_m): thick wall


def as_complex(impedance):
    return impedance.ReZ_ohm + 1j * impedance.ImZ_ohm


def test_thick_wall_impedance_is_the_resistive_wall_formula_and_inductive():
    radius, length = 10e-3, 1.0
    z = as_complex(round_chamber_impedance(copper_pipe(radius, length), FREQ, GAMMA))
    skin_depth = np.sqrt(2 * RHO_CU / (MU0 * 2 * np.pi * FREQ))
    expected = length * RHO_CU / (2 * np.pi * radius * skin_depth)  # Re Z = L rho / (2 pi b delta), Im Z = Re Z
    np.testing.assert_allclose(z.real, expected, rtol=0.01)
    np.testing.assert_allclose(z.imag, z.real, rtol=0.01)


def test_dipole_impedance_is_the_transverse_resistive_wall_relation_to_the_longitudinal_one():
    radius = 10e-3
    chamber = copper_pipe(radius)
    longitudinal = as_complex(round_chamber_impedance(chamber, FREQ, GAMMA))
    dipole = as_complex(round_chamber_dipole_impedance(chamber, FREQ, GAMMA))
    np.testing.assert_allclose(dipole, 2 * C / (2 * np.pi * FREQ * radius**2) * longitudinal, rtol=0.01)  # Z_dip = 2 c Z_long / (omega b^2)


def test_resistive_wall_scales_as_sqrt_frequency_sqrt_resistivity_length_and_inverse_radius():
    base = as_complex(round_chamber_impedance(copper_pipe(), FREQ, GAMMA))
    np.testing.assert_allclose(base[1:] / base[:-1], np.sqrt(10.0), rtol=0.01)
    bigger = as_complex(round_chamber_impedance(copper_pipe(radius=20e-3, length=3.0, rho=4 * RHO_CU), FREQ, GAMMA))
    np.testing.assert_allclose(bigger / base, 2.0 * 3.0 / 2.0, rtol=0.01)  # sqrt(4) * 3 / 2


def test_a_wall_split_into_identical_layers_equals_the_single_thick_wall():
    single = as_complex(round_chamber_impedance(copper_pipe(), FREQ, GAMMA))
    split = as_complex(round_chamber_impedance(copper_pipe(layers=[(RHO_CU, 0.0, 3e-3), (RHO_CU, 0.0, 1.0)]), FREQ, GAMMA))
    np.testing.assert_allclose(split, single, rtol=1e-9)


def test_the_conditioning_estimate_is_the_thick_wall_argument_and_warns_beyond_the_validated_range():
    radius = 10e-3
    chamber = copper_pipe(radius)
    skin_depth = math.sqrt(2 * RHO_CU / (MU0 * 2 * math.pi * 1e9))
    assert estimate_max_bessel_argument(chamber, np.array([1e9]), GAMMA) == pytest.approx(math.sqrt(2) * radius / skin_depth, rel=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_conditioning(chamber, np.array([1e9]), GAMMA)  # inside the validated range: silent
    with pytest.warns(RuntimeWarning, match="Bessel argument"):
        check_conditioning(chamber, np.array([1e15]), GAMMA)


def reference_impedance(m, radius, layers, freq, gamma, digits=60):
    """Unit length. Eqs. (2), (6), (7), (9), (11), (19), (20): every boundary condition in one linear system."""
    import mpmath as mp  # installed with torch (through sympy): fail, not skip, if that changes
    with mp.workdps(digits):
        c, mu0, g = mp.mpf(299792458), mp.mpf(MU0), mp.mpf(gamma)
        beta, omega = mp.sqrt(1 - 1 / g**2), 2 * mp.pi * mp.mpf(freq)
        k = omega / (beta * c)
        media, radii = [(mp.mpf(1), k / g)], [mp.mpf(radius)]  # (eps1, nu) of the vacuum, then of each layer
        for number, layer in enumerate(layers):
            rho, tau_ps, thickness, epsb = layer_fields(layer)
            sigma = 0 if math.isinf(rho) else 1 / mp.mpf(rho)
            eps1 = epsb + sigma / (1 + 1j * omega * tau_ps * mp.mpf("1e-12")) / (1j * omega * mu0**-1 * c**-2)
            media.append((eps1, k * mp.sqrt(1 - beta**2 * eps1)))
            if number < len(layers) - 1:
                radii.append(radii[-1] + mp.mpf(thickness))

        def column(region, r, kind, field):  # (E_s, G_s, E_theta / jk, G_theta / jk) of one unit constant
            eps1, nu = media[region]
            bessel, sign = (mp.besseli, 1) if kind == "I" else (mp.besselk, -1)
            f = bessel(m, nu * r)
            df = sign * nu * (bessel(m - 1, nu * r) + bessel(m + 1, nu * r)) / 2
            if field == "e":
                return [f, 0, -m * f / r / nu**2, beta * eps1 * df / nu**2]
            return [0, f, -beta * df / nu**2, m * f / r / nu**2]

        n = len(layers)
        unknowns = [(p, kind, field) for p in range(n + 1)
                    for kind in (("I",) if p == 0 else ("K",) if p == n else ("I", "K")) for field in "eg"]
        a, rhs = mp.zeros(4 * n), mp.zeros(4 * n, 1)
        for boundary, r in enumerate(radii):
            for col, (p, kind, field) in enumerate(unknowns):
                if p in (boundary, boundary + 1):
                    for row, value in enumerate(column(p, r, kind, field)):
                        a[4 * boundary + row, col] = value if p == boundary else -value
        for row, value in enumerate(column(0, radii[0], "K", "e")):  # the source field in the vacuum
            rhs[row] = -value
        scale = [max(abs(a[i, j]) for i in range(a.rows)) for j in range(a.cols)]
        for i in range(a.rows):
            for j in range(a.cols):
                a[i, j] /= scale[j]
        alpha = -mp.lu_solve(a, rhs)[0] / scale[0]
        if m == 0:
            return complex(1j * mu0 * omega * alpha / (2 * mp.pi * (beta * g) ** 2))
        return complex(1j * mu0 * c * k**2 * alpha / (4 * mp.pi * beta * g**4))


SOLVERS = (round_chamber_impedance, round_chamber_dipole_impedance)
HARD_WALLS = {  # radius, layers, frequency, gamma
    "low frequency, large gamma": (10e-3, [(RHO_CU, 0.027, 1.0)], 2.0, 1e5),
    "thin copper on steel in vacuum": (10e-3, [(RHO_CU, 0.027, 1e-7), (7e-7, 0.0, 2e-3), (math.inf, 0.0, 1.0)], 5e4, 6000.0),
    "slow beam, vacuum outside": (2e-3, [(RHO_CU, 0.027, 1e-7), (7e-7, 0.0, 2e-3), (math.inf, 0.0, 1.0)], 2.0, 2.0),
    "metallised ceramic": (10e-3, [(1e-6, 0.0, 5e-7), (1e12, 0.0, 5e-3, 9.0), (7e-7, 0.0, 1.0)], 1.0, 6000.0),
    "coating at high frequency": (5e-3, [(1e-5, 0.0, 1e-6), (RHO_CU, 0.027, 1.0)], 1e9, 100.0),
    "layer much thicker than the radius": (1e-3, [(7e-7, 0.0, 0.2), (RHO_CU, 0.027, 1.0)], 1.0, 100.0),
    "lossless dielectric, large argument": (5e-3, [(math.inf, 0.0, 5e-4, 9.5), (RHO_CU, 0.027, 1.0)], 124690858356.6, 100.0),
    "film in vacuum, very large gamma": (5e-3, [(RHO_CU, 0.027, 1e-9), (math.inf, 0.0, 0.0)], 1e6, 1e8),
}


@pytest.mark.parametrize("m", [0, 1])
@pytest.mark.parametrize("wall", HARD_WALLS)
def test_hard_walls_agree_with_the_high_precision_solution(wall, m):
    radius, layers, freq, gamma = HARD_WALLS[wall]
    z = as_complex(SOLVERS[m](RoundChamber(wall, radius, 1.0, layers), np.array([freq]), gamma))[0]
    assert z == pytest.approx(reference_impedance(m, radius, layers, freq, gamma), rel=1e-9, abs=0)


@pytest.mark.parametrize("gamma", [1.5, 30.0])
def test_a_perfectly_conducting_pipe_leaves_the_indirect_space_charge(gamma):
    radius, freq = 10e-3, np.array([1e6, 1e9])
    beta = math.sqrt(1 - 1 / gamma**2)
    k = 2 * np.pi * freq / (beta * C)
    x = k * radius / gamma
    chamber = copper_pipe(radius, rho=1e-30)
    monopole = 1j * MU0 * 2 * np.pi * freq / (2 * np.pi * (beta * gamma) ** 2) * kv(0, x) / iv(0, x)
    dipole = 1j * MU0 * C * k**2 / (4 * np.pi * beta * gamma**4) * kv(1, x) / iv(1, x)
    np.testing.assert_allclose(as_complex(round_chamber_impedance(chamber, freq, gamma, check=False)), monopole, rtol=1e-6)
    np.testing.assert_allclose(as_complex(round_chamber_dipole_impedance(chamber, freq, gamma, check=False)), dipole, rtol=1e-6)


@pytest.mark.parametrize("m", [0, 1])
def test_negative_frequencies_are_the_mirror_image_and_zero_is_undefined(m):
    z = as_complex(SOLVERS[m](copper_pipe(), np.array([-1e9, 0.0, 1e9]), GAMMA))
    assert z[0] == (-1) ** m * z[2].conjugate() and np.isnan(z[1])


def test_a_layer_of_infinite_thickness_hides_everything_outside_it():
    cut_off = copper_pipe(layers=[(RHO_CU, 0.0, math.inf), (7e-7, 0.0, 0.0)])
    z = as_complex(round_chamber_impedance(cut_off, FREQ, GAMMA))
    np.testing.assert_array_equal(z, as_complex(round_chamber_impedance(copper_pipe(), FREQ, GAMMA)))


def test_a_long_scan_equals_its_parts_and_does_not_share_the_input_array():
    freq = np.logspace(3, 11, 10_000)  # more than one internal chunk
    result = round_chamber_impedance(copper_pipe(), freq, GAMMA)
    picked = [0, 4095, 4096, 9999]
    np.testing.assert_allclose(as_complex(result)[picked], as_complex(round_chamber_impedance(copper_pipe(), freq[picked], GAMMA)),
                               rtol=1e-13)
    freq[0] = 0.0
    assert result.freq_Hz[0] == 1e3


@pytest.mark.parametrize("radius, layer, freq, gamma, message", [
    (0.0, (RHO_CU, 0.0, 1.0), 1e9, GAMMA, "radius_m"),
    (math.inf, (RHO_CU, 0.0, 1.0), 1e9, GAMMA, "radius_m"),
    (1e-2, (0.0, 0.0, 1.0), 1e9, GAMMA, "resistivity"),
    (1e-2, (RHO_CU, -1.0, 1.0), 1e9, GAMMA, "tau_ps"),
    (1e-2, (RHO_CU, 0.0, 1.0, math.nan), 1e9, GAMMA, "epsb"),
    (1e-2, (RHO_CU, 0.0, 1.0), math.inf, GAMMA, "frequencies"),
    (1e-2, (RHO_CU, 0.0, 1.0), 1e9, 1.0, "gamma"),
    (1e-2, (RHO_CU, 0.0, 1.0), 1e9, math.inf, "gamma"),
])
def test_unusable_inputs_are_refused(radius, layer, freq, gamma, message):
    with pytest.raises(ValueError, match=message):
        round_chamber_impedance(RoundChamber("bad", radius, 1.0, [layer]), np.array([freq]), gamma)


def test_a_wall_needs_layers_and_non_negative_thicknesses():
    for layers, message in (([], "at least one layer"), ([(RHO_CU, 0.0, -1.0), (RHO_CU, 0.0, 1.0)], "thickness")):
        with pytest.raises(ValueError, match=message):
            round_chamber_impedance(RoundChamber("bad", 1e-2, 1.0, layers), np.array([1e9]), GAMMA)


@pytest.mark.parametrize("call", [check_conditioning, round_chamber_impedance, round_chamber_dipole_impedance])
def test_the_large_argument_warning_names_the_calling_line(call):
    with pytest.warns(RuntimeWarning, match="Bessel argument") as record:
        call(copper_pipe(), np.array([1e15]), GAMMA)
    assert record[0].filename == __file__


def test_a_layer_of_zero_thickness_does_not_count_towards_the_argument():
    padded = copper_pipe(layers=[(1e-30, 0.0, 0.0), (RHO_CU, 0.0, 1.0)])
    assert estimate_max_bessel_argument(padded, FREQ, GAMMA) == estimate_max_bessel_argument(copper_pipe(), FREQ, GAMMA)


def test_frequency_scan_grids_have_the_requested_spacing_and_refinement():
    log = FreqScan(start_exp=3, stop_exp=5, scan_type=0, pts_per_decade=10).build_freq_hz()
    assert len(log) == 21 and log[0] == pytest.approx(1e3) and log[-1] == pytest.approx(1e5)
    np.testing.assert_allclose(log[1:] / log[:-1], 10 ** 0.1, rtol=1e-12)
    linear = FreqScan(start_exp=3, stop_exp=5, scan_type=1, lin_exp=3).build_freq_hz()
    np.testing.assert_allclose(np.diff(linear), 1e3, rtol=1e-12)
    refined = FreqScan(start_exp=3, stop_exp=5, scan_type=2, pts_per_decade=10, refine_fmin_THz=1, refine_fmax_THz=2,
                       refine_n=10).build_freq_hz()
    assert len(refined) == 21 + 11 and (np.diff(refined) > 0).all() and refined[-1] == pytest.approx(2e12)
