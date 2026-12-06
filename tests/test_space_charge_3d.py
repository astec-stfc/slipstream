"""The Cartesian 3D space-charge solver against closed-form fields.

A uniform ball (linear inside, Coulomb outside), a moving point charge (transverse field enhanced by gamma,
longitudinal field reduced by 1/gamma^2, B = beta z x E / c) and a point charge above the cathode (its image).
Probes are zero-charge particles, so they sample the field without adding to it. The last tests take non-axisymmetric
and flat bunches (uniform ellipsoids, Gaussians) through the Injector's own box fit and solve, against their exact fields.
"""
import functools
import math

import pytest
import torch
from scipy.integrate import quad

from slipstream.constants import C_LIGHT, EPS0_F_PER_M
from slipstream.tracking.native.injector import SpaceChargeSettings, _compute_space_charge_3d
from slipstream.tracking.native.space_charge import SpaceCharge3D

K = 1.0 / (4.0 * math.pi * EPS0_F_PER_M)
F64 = torch.float64
CHARGE_C = 1e-12


def test_uniform_ball_is_linear_inside_and_coulomb_outside_on_an_anisotropic_grid():
    radius, nodes = 1e-3, 33
    lattice = torch.arange(-6, 7, dtype=F64) * (radius / 6)
    gx, gy, gz = torch.meshgrid(lattice, lattice, lattice, indexing="ij")
    inside = gx**2 + gy**2 + gz**2 <= radius**2
    x, y, z = gx[inside], gy[inside], gz[inside]
    q = torch.full_like(x, CHARGE_C / x.numel())
    h = (radius / 5, radius / 6, radius / 7)  # different cells per axis: a swapped axis cannot pass
    solver = SpaceCharge3D(nodes, nodes, nodes, *h, *(-(nodes - 1) / 2 * hi for hi in h), device="cpu", dtype=F64)
    field = solver.solve(solver.deposit(x, y, z, q))
    for axis in range(3):
        for r in (0.5, 1.5):  # in units of the ball radius
            probe = [torch.zeros(1, dtype=F64) for _ in range(3)]
            probe[axis] = torch.tensor([r * radius], dtype=F64)
            exact = K * CHARGE_C * (r / radius**2 if r < 1 else 1 / (r * radius) ** 2)
            assert solver.gather(field[axis], *probe).item() == pytest.approx(exact, rel=0.03)


def point_charge_fields(gamma, rho, z0=0.0, cathode_image=False, cathode_z=0.0, nodes=32):
    """Fields at six probes around a point charge moving at ``gamma``; probes sit a rest-frame distance ``rho`` away
    on every axis, so the stretched box is a cube whatever ``gamma`` is. Probe 0 is the charge itself."""
    probes = torch.tensor([(0, 0, 0), (rho, 0, 0), (-rho, 0, 0), (0, rho, 0), (0, -rho, 0),
                           (0, 0, rho / gamma), (0, 0, -rho / gamma)], dtype=F64)
    q = torch.zeros(7, dtype=F64)
    q[0] = CHARGE_C
    zero = torch.zeros(7, dtype=F64)
    uz = torch.full((7,), C_LIGHT * math.sqrt(gamma**2 - 1), dtype=F64)
    settings = SpaceChargeSettings(geometry="3d", cathode_image=cathode_image, n_xyz=[nodes] * 3)
    return _compute_space_charge_3d(probes[:, 0], probes[:, 1], probes[:, 2] + z0, q, zero, zero, uz,
                                    "cpu", F64, {}, settings, cathode_z)


@pytest.mark.parametrize("gamma", [1.5, 3.0, 10.0])
def test_moving_point_charge_has_gamma_enhanced_transverse_and_gamma_squared_reduced_longitudinal_field(gamma):
    rho = 10e-3
    beta = math.sqrt(1 - 1 / gamma**2)
    coulomb = K * CHARGE_C / rho**2
    Ex, Ey, Ez, Bx, By, Bz = point_charge_fields(gamma, rho)
    for probe, sign in ((1, 1), (2, -1)):
        assert Ex[probe].item() == pytest.approx(sign * gamma * coulomb, rel=0.01)
    for probe, sign in ((3, 1), (4, -1)):
        assert Ey[probe].item() == pytest.approx(sign * gamma * coulomb, rel=0.01)
    for probe, sign in ((5, 1), (6, -1)):  # on the axis, ahead of and behind the charge: (gamma d)^2 = rho^2
        assert Ez[probe].item() == pytest.approx(sign * coulomb, rel=0.01)
    # B = beta zhat x E / c at every probe, and no longitudinal B
    torch.testing.assert_close(By, beta / C_LIGHT * Ex, rtol=1e-12, atol=0)
    torch.testing.assert_close(Bx, -beta / C_LIGHT * Ey, rtol=1e-12, atol=0)
    assert not Bz.any()


def test_cathode_image_charge_matches_the_closed_form():
    h = 5e-3  # the charge sits h above the cathode and the image -h below it
    Ex, Ey, Ez, *_ = point_charge_fields(1.0 + 1e-9, h, z0=h, cathode_image=True)
    coulomb = K * CHARGE_C / h**2
    # on the cathode under the charge, both fields add: -2 kQ / h^2 (probe 6 is at z = h - rho = 0)
    assert Ez[6].item() == pytest.approx(-2 * coulomb, rel=0.02)
    # on the axis at 2h: charge at distance h, image (opposite sign) at 3h
    assert Ez[5].item() == pytest.approx(coulomb * (1 - 1 / 9), rel=0.02)
    # beside the charge at (h, 0, h): charge at h, image at sqrt(5) h
    assert Ex[1].item() == pytest.approx(coulomb * (1 - 5 ** -1.5), rel=0.02)


# ---- Non-axisymmetric and flat beams against exact fields -------------------------------------------------------
#
# Two charge distributions whose field has a closed form for any aspect ratio: the uniform ellipsoid (linear inside,
# depolarisation integrals) and the 3D Gaussian (one smooth integral). Both are sampled on a regular lattice, not at
# random, so the comparison has no shot noise. The lattice spacing must stay below the mesh cell: a coarser lattice
# aliases onto the mesh and spoils the weak field along the long axis of a flat bunch by 4-12 % (a direct pair sum
# over the same particles gives the same deficit, so it is the sample, not the solver).

MESH = 32  # the default SpaceChargeSettings.n_xyz
PADDING = 0.05  # box_padding_3d, the default, set explicitly below
BOX = 1.0 + 2 * PADDING  # the production box is the particle extent plus the padding on each side


def solve_in_production_path(x, y, z, q, gamma, mesh=MESH):
    """Lab-frame (Ex, Ey, Ez) at the particles, through the Injector's own box fit, stretch and solve."""
    zero = torch.zeros_like(x)
    uz = torch.full_like(x, C_LIGHT * math.sqrt(gamma**2 - 1))
    settings = SpaceChargeSettings(geometry="3d", cathode_image=False, n_xyz=[mesh] * 3, box_padding_3d=PADDING)
    return _compute_space_charge_3d(x, y, z, q, zero, zero, uz, "cpu", F64, {}, settings, -1e3)[:3]


def ellipsoid_slopes(a):
    """dE_i/dx_i (V/m per m) inside a uniform ellipsoid of semi-axes ``a`` carrying CHARGE_C:
    rho a1 a2 a3 / (2 eps0) * int_0^inf ds / ((a_i^2 + s) sqrt(prod_j (a_j^2 + s))). Sphere: rho / (3 eps0)."""
    scale = max(a)
    b = [v / scale for v in a]
    rho = CHARGE_C / (4 / 3 * math.pi * a[0] * a[1] * a[2])

    def integral(i):
        def integrand(u):  # s = exp(u) covers semi-axes of any ratio
            s = math.exp(u)
            return s / ((b[i] ** 2 + s) * math.sqrt((b[0] ** 2 + s) * (b[1] ** 2 + s) * (b[2] ** 2 + s)))
        return quad(integrand, -60, 40, epsabs=0, epsrel=1e-12, limit=500, points=[math.log(v * v) for v in b])[0]

    return [rho * a[0] * a[1] * a[2] / (2 * EPS0_F_PER_M) * integral(i) / scale**3 for i in range(3)]


def uniform_ellipsoid(a, spacing):
    """Equal charges on a cubic lattice of the given spacing, inside the ellipsoid of semi-axes ``a``."""
    axes = [torch.arange(-math.floor(v / spacing), math.floor(v / spacing) + 1, dtype=F64) * spacing for v in a]
    gx, gy, gz = torch.meshgrid(*axes, indexing="ij")
    inside = (gx / a[0]) ** 2 + (gy / a[1]) ** 2 + (gz / a[2]) ** 2 <= 1
    x, y, z = gx[inside], gy[inside], gz[inside]
    return x, y, z, torch.full_like(x, CHARGE_C / x.numel())


# (lab semi-axes in units of 1 mm, gamma): a sphere, prolate and oblate shapes, a disc, and 10:1 ribbons; at gamma = 3
# the rest-frame box is stretched in z, which also makes it flatter or rounder.
ELLIPSOIDS = [
    ((1, 1, 1), 1.0), ((3, 1, 1), 1.0), ((1, 1, 3), 1.0), ((1, 1, 0.3), 1.0), ((10, 1, 1), 1.0),
    ((1, 1, 1), 3.0), ((10, 1, 1), 3.0), ((5, 3, 1), 3.0), ((1, 1, 0.3), 3.0),
]


@pytest.mark.parametrize("semi_axes_mm, gamma", ELLIPSOIDS)
def test_uniform_ellipsoid_has_its_exact_linear_field_at_any_aspect_ratio(semi_axes_mm, gamma):
    a = [v * 1e-3 for v in semi_axes_mm]
    rest = [a[0], a[1], gamma * a[2]]  # the solve is in the rest frame, where z is stretched by gamma
    # Particles and box are stretched alike, so the mesh cell, in lab units, is 2 BOX a_i / (MESH - 1) at any gamma:
    # the lattice spacing is 0.6 of the thinnest one.
    spacing = 0.6 * BOX * min(a) * 2 / (MESH - 1)
    x, y, z, q = uniform_ellipsoid(a, spacing)
    exact = ellipsoid_slopes(rest)
    exact = [gamma * exact[0], gamma * exact[1], gamma * exact[2]]  # E_x = gamma E'_x, E_z = E'_z, z' = gamma z
    fields = solve_in_production_path(x, y, z, q, gamma)
    inner = (x / a[0]) ** 2 + (y / a[1]) ** 2 + (z / a[2]) ** 2 <= 0.25  # keep clear of the surface
    for coordinate, field, slope in zip((x, y, z), fields, exact):
        c, e = coordinate[inner], field[inner]
        assert (c * e).sum().item() / (c * c).sum().item() == pytest.approx(slope, rel=0.01)  # measured <= 0.6 %
        assert ((e - slope * c) ** 2).mean().sqrt().item() < 0.02 * slope * c.abs().max().item()  # measured <= 0.6 %


def gaussian_field(sigma, point):
    """Exact field (V/m) of a 3D Gaussian carrying CHARGE_C at ``point``, from 1/r = 2/sqrt(pi) int_0^inf exp(-q^2 r^2) dq:
    E_i = K Q 2/sqrt(pi) int_0^inf dq 2 q^2 x_i / (1 + 2 s_i^2 q^2) exp(-q^2 sum_j x_j^2 / (1 + 2 s_j^2 q^2))
    / sqrt(prod_j (1 + 2 s_j^2 q^2))."""
    scale = min(sigma)
    s = [v / scale for v in sigma]
    p = [v / scale for v in point]

    def component(i):
        def integrand(t):
            d = [1 + 2 * s[j] ** 2 * t * t for j in range(3)]
            return (2 * t * t * p[i] / d[i] * math.exp(-t * t * sum(p[j] ** 2 / d[j] for j in range(3)))
                    / math.sqrt(d[0] * d[1] * d[2]))
        return quad(integrand, 0, math.inf, epsabs=0, epsrel=1e-11, limit=400)[0]

    return [K * CHARGE_C * 2 / math.sqrt(math.pi) * component(i) / scale**2 for i in range(3)]


def gaussian_lattice(sigma, n, cut=4.0):
    """``n`` points per axis, evenly spaced over +-``cut`` sigma, weighted by the Gaussian: a smooth sample whose
    extent (so the production box) is that of a bunch of ~10^5 particles."""
    axes, weights = [], []
    for s in sigma:
        u = torch.linspace(-cut, cut, n, dtype=F64)
        axes.append(u * s)
        weights.append(torch.exp(-0.5 * u * u))
    gx, gy, gz = torch.meshgrid(*axes, indexing="ij")
    wx, wy, wz = torch.meshgrid(*weights, indexing="ij")
    w = (wx * wy * wz).reshape(-1)
    return gx.reshape(-1), gy.reshape(-1), gz.reshape(-1), CHARGE_C * w / w.sum()


# Probes at 0.3 to 2 sigma, on and off the axes; zero charge, inside the sample, so they do not change the box.
PROBES = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1.2, 0.7, -0.9), (-0.5, 1.5, 0.5), (2, 0, 0), (0, 2, 0), (0, 0, 2), (0.3, 0.3, 0.3)]


@functools.lru_cache(maxsize=None)
def gaussian_field_error(sigma_mm, gamma, mesh):
    """``(worst, core)`` for lab sigmas and mesh nodes per axis. ``worst`` is the largest |E - E_exact| / |E_exact| over
    PROBES (the probes on an axis carry only that axis' component, so the weak long-axis field of a flat bunch is
    judged on its own); ``core`` is the mean of E . E_exact / |E_exact|^2 - 1 over the three probes at 1 sigma on an axis."""
    sigma = [v * 1e-3 for v in sigma_mm]
    n = math.ceil((mesh - 1) / (0.4 * BOX)) + 1  # lattice spacing 0.4 of a mesh cell (the box is 8 sigma + padding)
    x, y, z, q = gaussian_lattice(sigma, n)
    probes = torch.tensor([[p[i] * sigma[i] for i in range(3)] for p in PROBES], dtype=F64)
    count = x.numel()
    fields = solve_in_production_path(torch.cat([x, probes[:, 0]]), torch.cat([y, probes[:, 1]]),
                                      torch.cat([z, probes[:, 2]]), torch.cat([q, torch.zeros(len(PROBES), dtype=F64)]),
                                      gamma, mesh)
    worst, core = 0.0, 0.0
    for row, probe in enumerate(probes.tolist()):
        exact = gaussian_field([sigma[0], sigma[1], gamma * sigma[2]], [probe[0], probe[1], gamma * probe[2]])
        exact = torch.tensor([gamma * exact[0], gamma * exact[1], exact[2]], dtype=F64)  # E_x = gamma E'_x, E_z = E'_z
        got = torch.stack([f[count + row] for f in fields])
        worst = max(worst, ((got - exact).norm() / exact.norm()).item())
        if row < 3:
            core += ((got @ exact) / (exact @ exact) - 1).item() / 3
    return worst, core


SIGMAS = [(1, 1, 1), (3, 1, 2), (10, 1, 3)]


@pytest.mark.parametrize("sigma_mm", SIGMAS)
@pytest.mark.parametrize("gamma", [1.0, 3.0])
def test_gaussian_bunch_field_is_exact_to_the_mesh_resolution_at_any_aspect_ratio(sigma_mm, gamma):
    (coarse, core), (fine, _) = gaussian_field_error(sigma_mm, gamma, MESH), gaussian_field_error(sigma_mm, gamma, 2 * MESH)
    # The cell is 0.28 sigma on 32 nodes across a +-4 sigma box; CIC and the cell-averaged kernel smooth the bunch, so
    # the field comes out low (5 % in the core, 7.2-7.5 % at the worst probe). Measured: 1.8-1.9 % on 64 nodes.
    assert -0.07 < core < -0.03
    assert coarse < 0.085
    assert fine < 0.025
    assert 3.0 < coarse / fine < 5.0  # second order in the cell size (4)


@pytest.mark.parametrize("gamma", [1.0, 3.0])
def test_gaussian_bunch_error_does_not_depend_on_the_aspect_ratio(gamma):
    worst = [gaussian_field_error(sigma, gamma, MESH)[0] for sigma in SIGMAS]
    core = [gaussian_field_error(sigma, gamma, MESH)[1] for sigma in SIGMAS]
    assert max(worst) - min(worst) < 0.005  # measured 0.3 percentage points
    assert max(core) - min(core) < 0.005  # measured 0.1
