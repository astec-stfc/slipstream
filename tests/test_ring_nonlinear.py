"""Independent numerical references for native nonlinear ring analysis."""
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from slipstream.analysis import nonlinear as nl
from slipstream.tracking.native import ring_warp, warp_kernels
from slipstream.tracking.native.elements import _multipole_kick_increments, track_element
from slipstream.tracking.native.lattice_import import ElementSpec, parse_elegant_lattice
from slipstream.tracking.native.ring import RingMap


def fodo(skew=0.0):
    cell = [ElementSpec("QF", "quad", 0.2, k1=1.5), ElementSpec("D", "drift", 1),
            ElementSpec("QD", "quad", 0.2, k1=-1.35), ElementSpec("S", "sext", 0.1, k2=10,
            skew_multipoles=((1, skew),) if skew else ()), ElementSpec("D", "drift", 1)]
    return RingMap(cell * 3, 3e9, device="cpu", dtype=torch.float64, n_kicks=4)


def quad_matrix(k, length):
    if k == 0:
        return torch.tensor([[1., length], [0., 1.]], dtype=torch.float64)
    w = math.sqrt(abs(k))
    c, s = (math.cos(w * length), math.sin(w * length)) if k > 0 else (math.cosh(w * length), math.sinh(w * length))
    return torch.tensor([[c, s / w], [-math.copysign(w, k) * s, c]], dtype=torch.float64)


def test_linear_optics_closed_form_and_gradient():
    ring = fodo()
    opt = nl.linear_optics(ring)
    for sign, tune, beta in ((1, opt.Qx, opt.beta_x), (-1, opt.Qy, opt.beta_y)):
        M = torch.eye(2, dtype=torch.float64)
        for s in ring.specs:
            M = quad_matrix(sign * s.k1, s.length) @ M
        sinmu = torch.sign(M[0, 1]) * torch.sqrt(1 - (M.trace() / 2)**2)
        q = torch.remainder(torch.atan2(sinmu, M.trace() / 2) / (2 * math.pi), 1)
        torch.testing.assert_close(tune, q, atol=2e-9, rtol=0)
        torch.testing.assert_close(beta, M[0, 1] / sinmu, atol=1e-7, rtol=0)
    k = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    tune = nl.linear_optics(ring.with_strengths(k1={"QF": k}), create_graph=True).Qx
    grad = torch.autograd.grad(tune, k)[0]
    eps = 1e-5
    fd = (nl.linear_optics(ring.with_strengths(k1={"QF": k.detach() + eps})).Qx
          - nl.linear_optics(ring.with_strengths(k1={"QF": k.detach() - eps})).Qx) / (2 * eps)
    torch.testing.assert_close(grad, fd, rtol=1e-7, atol=1e-9)


def analytic_fodo(ring, k_qf):
    planes = []
    for sign in (1, -1):
        M = torch.eye(2, dtype=torch.float64)
        for s in ring.specs:
            M = quad_matrix(sign * (k_qf if s.name == "QF" else s.k1), s.length) @ M
        planes.append(M)
    return torch.block_diag(*planes)


def test_linear_map_matches_analytic_fodo_and_knob_derivative():
    # 16 kicks: order-6 slicing error 1e-12 (4e-9 at 4). The sextupole has no linear part at the origin.
    ring = RingMap(fodo().specs, 3e9, device="cpu", dtype=torch.float64, n_kicks=16)
    k = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    lm = nl.linear_map(ring.with_strengths(k1={"QF": k}), create_graph=True)
    torch.testing.assert_close(lm.M[:4, :4], analytic_fodo(ring, 1.5), rtol=0, atol=1e-11)
    grad = torch.stack([torch.autograd.grad(v, k, retain_graph=True)[0] for v in lm.M[:4, :4].flatten()])
    eps = 1e-6
    fd = (analytic_fodo(ring, 1.5 + eps) - analytic_fodo(ring, 1.5 - eps)) / (2 * eps)
    torch.testing.assert_close(grad.reshape(4, 4), fd, rtol=0, atol=1e-7)


def test_linear_map_error_is_second_order():
    ring = fodo()
    lm = nl.linear_map(ring)
    z = torch.tensor([1e-3, 2e-4, -8e-4, 1e-4, 0., 1e-3], dtype=torch.float64)
    big, small = ((lm(s * z) - ring.turn(s * z))[:4].norm() for s in (1.0, 0.5))
    assert 3.5 < big / small < 4.5


def test_linear_map_sections_compose_about_an_off_axis_orbit():
    ring = fodo().with_alignments(dx={"QF": torch.tensor(1e-3, dtype=torch.float64)})
    full = nl.linear_map(ring)
    first = nl.linear_map(ring, stop=7)
    second = nl.linear_map(ring, origin=first.image, start=7)
    z = torch.tensor([[1e-3, 0., 5e-4, 0., 0., 1e-4], [0., 1e-4, 0., 0., 0., 0.]], dtype=torch.float64)
    assert full.image[0].abs() > 1e-5
    torch.testing.assert_close(second(first(z)), full(z), rtol=0, atol=1e-14)
    torch.testing.assert_close(full(torch.zeros_like(z)), ring.turn(torch.zeros_like(z)), rtol=0, atol=1e-14)


@pytest.mark.parametrize("kwargs", [{"start": -1}, {"start": 3, "stop": 3}, {"stop": 99}, {"origin": [0.0] * 4}])
def test_linear_map_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError, match="start|origin"):
        nl.linear_map(fodo(), **kwargs)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_linear_map_of_double_single_ring_is_float64_on_the_ring_device(device):
    ref = fodo()
    ds = RingMap(ref.specs, 3e9, device=device, n_kicks=4, double_single=True)
    lm = nl.linear_map(ds)
    assert lm.M.device.type == lm.origin.device.type == lm.image.device.type == device
    torch.testing.assert_close(lm.M.cpu(), nl.linear_map(ref).M, rtol=0, atol=1e-14)
    with pytest.raises(ValueError, match="create_graph"):
        nl.linear_map(ds, create_graph=True)


@pytest.mark.parametrize("analysis", [nl.closed_orbit, nl.linear_optics, nl.coupled_optics, nl.chromaticity, nl.linear_map])
def test_double_single_ring_refuses_strength_gradients_instead_of_dropping_them(analysis):
    """#97: a ``double_single`` ring holds its strengths as floats, so the gradient of its optics was silently ``None``."""
    k = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    ds = RingMap(fodo().specs, 3e9, device="cpu", n_kicks=4, double_single=True).with_strengths(k1={"QF": k})
    with pytest.raises(ValueError, match="create_graph"):
        analysis(ds, create_graph=True)


def test_a_float64_ring_keeps_the_strength_gradient_and_a_double_single_ring_still_gives_optics():
    k = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    ds = RingMap(fodo().specs, 3e9, device="cpu", n_kicks=4, double_single=True)
    ring = fodo()  # the gradient equals a central difference of the tune
    tune = lambda v: nl.linear_optics(ring.with_strengths(k1={"QF": v})).Qx  # noqa: E731
    grad = torch.autograd.grad(nl.linear_optics(ring.with_strengths(k1={"QF": k}), create_graph=True).Qx, k)[0]
    h = 1e-6
    fd = (tune(torch.tensor(1.5 + h, dtype=torch.float64)) - tune(torch.tensor(1.5 - h, dtype=torch.float64))) / (2 * h)
    torch.testing.assert_close(grad, fd, rtol=1e-6, atol=0)
    # without create_graph the double_single ring still works
    assert nl.linear_optics(ds).Qx.item() == pytest.approx(nl.linear_optics(ring).Qx.item(), abs=1e-12)


def test_linear_map_is_a_snapshot_and_returns_its_own_dtype():
    origin = torch.zeros(6, dtype=torch.float64)
    lm = nl.linear_map(fodo(), origin=origin)
    origin[0] = 1e-3
    assert lm.origin[0] == 0
    assert lm(torch.zeros(3, 6, dtype=torch.float32)).dtype == torch.float64
    narrow = nl.LinearMap(*(v.float() for v in lm))
    assert narrow(torch.zeros(3, 6, dtype=torch.float64)).dtype == torch.float32


def test_naff_batched_frequency_and_gradient():
    n = torch.arange(512, dtype=torch.float64)
    q = torch.tensor([.231234, .374321], dtype=torch.float64, requires_grad=True)
    signal = torch.exp(2j * math.pi * q[:, None] * n)
    result = nl.naff(signal)[0]
    torch.testing.assert_close(result, q, rtol=0, atol=1e-9)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), q)[0], torch.ones_like(q), rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 6])
@pytest.mark.parametrize("skew", [False, True])
def test_general_multipole_against_complex_polynomial(order, skew):
    x = torch.tensor([.02, -.03], dtype=torch.float64)
    y = torch.tensor([-.04, .01], dtype=torch.float64)
    strength = torch.tensor(2.3, dtype=torch.float64, requires_grad=True)
    kwargs = {"skew_multipoles" if skew else "multipoles": ((order, strength),)}
    dx, dy = _multipole_kick_increments(x, y, 0., 0., .7, 0., **kwargs)
    field = (1j if skew else 1) * strength * torch.complex(x, y)**order / math.factorial(order)
    torch.testing.assert_close(dx, -.7 * field.real)
    torch.testing.assert_close(dy, .7 * field.imag)
    grad = torch.autograd.grad(dx.sum() + dy.sum(), strength)[0]
    torch.testing.assert_close(grad, (dx.sum() + dy.sum()).detach() / strength.detach())


def test_koct_and_thin_mult_parser_transport(tmp_path):
    path = tmp_path / "multipoles.lte"
    path.write_text("O: KOCT,L=.2,K3=12\nM: MULT,L=0,ORDER=4,KNL=3,FACTOR=2\nR: LINE=(O,M)\n")
    specs = parse_elegant_lattice(path, "R")
    assert specs[0].k3 == 12
    assert specs[1].integrated_multipoles == ((4, 6.),)
    r = RingMap([specs[1]], 3e9, device="cpu")
    u = torch.tensor([[.02, 0., .03, 0., 0., 0.]], dtype=torch.float64)
    actual = r.turn(u)
    field = 6 * torch.complex(u[:, 0], u[:, 2])**4 / math.factorial(4)
    torch.testing.assert_close(actual[:, 1], -field.real)
    torch.testing.assert_close(actual[:, 3], field.imag)
    with pytest.raises(NotImplementedError, match="multipoles"):
        RingMap(specs, 3e9, device="cpu", double_single=True)


def test_octupole_tracking_and_symplectic_jacobian():
    r = RingMap([ElementSpec("O", "oct", .2, k3=3000)], 3e9, device="cpu", n_kicks=8)
    u = torch.tensor([.002, .0001, -.001, -.0002, 0., .01], dtype=torch.float64)
    out = r.turn(u)
    drift = RingMap([ElementSpec("D", "drift", .2)], 3e9, device="cpu").turn(u)
    assert (out - drift).abs().max() > 1e-7
    jac = torch.autograd.functional.jacobian(lambda a: r.turn(a)[:4], u)[:, :4]
    J = torch.tensor([[0., 1, 0, 0], [-1., 0, 0, 0], [0., 0, 0, 1], [0., 0, -1., 0]], dtype=torch.float64)
    torch.testing.assert_close(jac.T @ J @ jac, J, atol=1e-12, rtol=1e-12)


@pytest.mark.slow
def test_coupled_normal_modes_and_tracked_tunes():
    r = fodo(skew=.2)
    with pytest.raises(ValueError, match="coupled"):
        nl.linear_optics(r)
    opt = nl.coupled_optics(r)
    N = opt.normalizer
    J = N.new_tensor([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]])
    torch.testing.assert_close(N.T @ J @ N, J, atol=1e-11, rtol=1e-11)
    rotation = torch.linalg.solve(N, opt.M[:4, :4] @ N)
    for i, q in enumerate(opt.tunes):
        c, s = torch.cos(2 * math.pi * q), torch.sin(2 * math.pi * q)
        block = torch.stack((torch.stack((c, s)), torch.stack((-s, c))))
        torch.testing.assert_close(rotation[2*i:2*i+2, 2*i:2*i+2], block, atol=1e-11, rtol=1e-11)
    knob = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    q = nl.coupled_optics(r.with_strengths(k1={"QF": knob}), create_graph=True).tunes[0]
    grad = torch.autograd.grad(q, knob)[0]
    eps = 1e-5
    fd = (nl.coupled_optics(r.with_strengths(k1={"QF": knob.detach()+eps})).tunes[0]
          - nl.coupled_optics(r.with_strengths(k1={"QF": knob.detach()-eps})).tunes[0]) / (2 * eps)
    torch.testing.assert_close(grad, fd, atol=1e-8, rtol=1e-6)
    normal = N.new_tensor([1e-6, 0, 1e-6, 0])
    state = opt.closed_orbit.clone()
    state[:4] += N @ normal
    record = r.track(state, 256, record_every=1).tbt
    signals = nl.coupled_signals(record, opt)
    actual = torch.stack([nl.naff(z)[0] for z in signals])
    torch.testing.assert_close(actual, opt.tunes, atol=1e-7, rtol=0)


def test_per_element_loss_map_and_decimated_memory():
    r = RingMap([ElementSpec("A", "drift", 1), ElementSpec("B", "drift", 2)], 3e9, device="cpu")
    state = torch.zeros(10000, 6, dtype=torch.float64)
    state[0, 1] = .02
    result = r.track_loss_map(state, 4, element_apertures={"B": (.03, .05)}, record_every=2)
    assert result.loss_turn[0] == 0 and result.loss_element[0] == 1
    assert result.loss_s_m[0] == 3
    assert torch.equal(result.state[0], torch.zeros(6, dtype=torch.float64))
    assert (result.loss_turn[1:] == -1).all()
    assert result.tbt.shape == (2, 10000, 4)
    assert result.tbt.numel() * result.tbt.element_size() == 2 * 10000 * 4 * 8


def test_public_ring_map():
    from slipstream import RingMap as PublicRingMap
    assert PublicRingMap is RingMap


def test_chromaticity_gradient_and_strength_ensemble():
    r = fodo()
    k = torch.tensor(10., dtype=torch.float64, requires_grad=True)
    xi = nl.chromaticity(r.with_strengths(k2={"S": k}), create_graph=True)[0]
    grad = torch.autograd.grad(xi, k)[0]
    eps = .01
    fd = (nl.chromaticity(r.with_strengths(k2={"S": k.detach()+eps}))[0]
          - nl.chromaticity(r.with_strengths(k2={"S": k.detach()-eps}))[0]) / (2 * eps)
    torch.testing.assert_close(grad, fd, atol=1e-7, rtol=1e-5)
    strengths = torch.tensor([[1.49], [1.51]], dtype=torch.float64)
    state = torch.zeros(2, 3, 6, dtype=torch.float64)
    state[..., 0] = 1e-3
    actual = r.with_strengths(k1={"QF": strengths}).track(state, 3).state
    expected = torch.stack([r.with_strengths(k1={"QF": v}).track(state[i], 3).state for i, v in enumerate(strengths)])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.slow
def test_da_rectangular_geometry_and_linear_frequency_map():
    drift = RingMap([ElementSpec("D", "drift", 1)], 3e9, device="cpu")
    zero, one = torch.tensor(0., dtype=torch.float64), torch.tensor(1., dtype=torch.float64)
    opt = nl.LinearOptics(torch.zeros(6, dtype=torch.float64), torch.eye(6, dtype=torch.float64), zero, zero, one, zero, one, zero)
    result = nl.dynamic_aperture(drift, .1, 2, n_angles=9, n_r=16, refine=2, aperture=(.03, .02), opt=opt)
    theta = result.angle_rad
    expected = torch.minimum(.03 / torch.cos(theta).abs(), .02 / torch.sin(theta).abs())
    torch.testing.assert_close(result.radius_m, expected, rtol=0, atol=.1 / 16**3)
    r = fodo()
    r = RingMap([replace(s, k2=0.) for s in r.specs], 3e9, device="cpu", n_kicks=4)
    optics = nl.linear_optics(r)
    fmap = nl.frequency_map(r, (1e-6, 2e-6), (1e-6, 2e-6), nx=2, ny=2, n_turns=512, opt=optics)
    torch.testing.assert_close(fmap.Qx, optics.Qx.expand(2, 2), rtol=0, atol=1e-8)
    torch.testing.assert_close(fmap.Qy, optics.Qy.expand(2, 2), rtol=0, atol=1e-8)
    assert (fmap.diffusion < -8).all()


def test_million_particles_without_recording():
    r = RingMap([ElementSpec("D", "drift", .1)], 3e9, device="cpu")
    state = torch.zeros(1_000_000, 6, dtype=torch.float64)
    result = r.track(state, 2)
    assert result.state.shape == state.shape and result.tbt is None
    assert result.state.numel() * result.state.element_size() == 48_000_000
    assert (result.loss_turn == -1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
@pytest.mark.parametrize("exact_dipole", [True, False])
def test_cuda_warp_turn_matches_cpu(exact_dipole):
    # Field-free drift/sextupole/bend take the one-step path; the rest are sliced.
    specs = [ElementSpec("D", "drift", .5), ElementSpec("QF", "quad", .3, k1=1.5),
             ElementSpec("S", "sext", .1, k2=30.), ElementSpec("SZ", "sext", .1),
             ElementSpec("B", "bend", 1., angle=.2, e1=.1, e2=.05, hgap=.02, edge_order=2),
             ElementSpec("BQ", "bend", 1., angle=.2, k1=-.3, k2=2.),
             ElementSpec("QD", "quad", .3, k1=-1.5, dx=1e-4, tilt=2e-3)]
    cpu = RingMap(specs, 1e9, device="cpu", dtype=torch.float64, exact_dipole=exact_dipole)
    cuda = RingMap(specs, 1e9, device="cuda", dtype=torch.float64, exact_dipole=exact_dipole)
    if cuda._warp_params is None:
        pytest.skip("Warp unavailable")
    state = torch.tensor([[.002, .0001, -.001, -.0002, 0., .01], [-.003, .0002, .0015, .0001, 1e-4, -.005]],
                         dtype=torch.float64)
    torch.testing.assert_close(cuda.turn(state.cuda()).cpu(), cpu.turn(state), atol=1e-14, rtol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_cuda_warp_closed_orbit_matches_cpu():
    # Offset quads give a nonzero orbit, so Newton needs Jacobian steps after Warp residuals.
    specs = [ElementSpec("QF", "quad", .2, k1=1.2, dx=2e-4), ElementSpec("D", "drift", 1.),
             ElementSpec("B", "bend", .5, angle=.1, e1=.05), ElementSpec("QD", "quad", .2, k1=-1.2, dy=1e-4),
             ElementSpec("D", "drift", 1.)] * 4
    cpu = RingMap(specs, 1e9, device="cpu", dtype=torch.float64)
    cuda = RingMap(specs, 1e9, device="cuda", dtype=torch.float64)
    if cuda._warp_params is None:
        pytest.skip("Warp unavailable")
    for delta in (0.0, 2e-3):
        expected = nl.closed_orbit(cpu, delta)
        assert expected[:4].abs().max() > 1e-5
        torch.testing.assert_close(nl.closed_orbit(cuda, delta).cpu(), expected, atol=1e-12, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_cuda_higher_multipole_matches_cpu():
    specs = [ElementSpec("O", "oct", .2, k3=3000, skew_multipoles=((2, 5.),))]
    cpu = RingMap(specs, 3e9, device="cpu")
    cuda = RingMap(specs, 3e9, device="cuda", dtype=torch.float64)
    assert cuda._warp_params is None
    state = torch.tensor([[.002, .0001, -.001, -.0002, 0., .01]], dtype=torch.float64)
    torch.testing.assert_close(cuda.turn(state.cuda()).cpu(), cpu.turn(state), atol=1e-14, rtol=1e-12)


@pytest.mark.parametrize("kwargs", [
    {"length": .2, "integrated_multipoles": ((3, 1.),)},
    {"length": 0., "k3": 1.},
    {"length": .2, "multipoles": ((-1, 1.),)},
])
def test_invalid_new_multipole_parameters_fail(kwargs):
    s = ElementSpec("M", "multipole", **kwargs)
    r = RingMap([s], 3e9, device="cpu")
    with pytest.raises(ValueError, match="multipole"):
        r.turn(torch.zeros(1, 6, dtype=torch.float64))


def test_footprint_lost_launch_keeps_strength_gradient_finite():
    from slipstream.analysis.nonlinear_opt import Footprint, build_launches
    r = fodo()
    opt = nl.linear_optics(r)
    launches = build_launches({0.: opt}, amps_mm=[1000.], chrom_deltas=[])
    objective = Footprint(launches, opt, (0., 0.), n_turns=32, loss_aperture=.01)
    knob = torch.tensor(10., dtype=torch.float64, requires_grad=True)
    loss = objective.loss(r.with_strengths(k2={"S": knob}))
    grad = torch.autograd.grad(loss, knob)[0]
    assert torch.isfinite(loss) and torch.isfinite(grad)


def test_detuning_fit_against_exact_action_rotation():
    class ActionRotation(RingMap):
        def turn(self, state, eager=False):
            x, px, y, py, tau, delta = state.unbind(-1)
            jx, jy = (x*x + px*px) / 2, (y*y + py*py) / 2
            mux = 2 * math.pi * (.231234 + self.coefficient*jx + 4*jy)
            muy = 2 * math.pi * (.374321 + 4*jx + 5*jy)
            return torch.stack((x*torch.cos(mux)+px*torch.sin(mux),
                                -x*torch.sin(mux)+px*torch.cos(mux),
                                y*torch.cos(muy)+py*torch.sin(muy),
                                -y*torch.sin(muy)+py*torch.cos(muy), tau, delta), -1)
    r = ActionRotation([], 3e9, device="cpu")
    r.coefficient = torch.tensor(3., dtype=torch.float64, requires_grad=True)
    zero, one = torch.tensor(0., dtype=torch.float64), torch.tensor(1., dtype=torch.float64)
    opt = nl.LinearOptics(torch.zeros(6, dtype=torch.float64), torch.eye(6, dtype=torch.float64),
                         torch.tensor(.231234), torch.tensor(.374321), one, zero, one, zero)
    result = nl.detuning(r, .01, .01, n_amp=5, n_turns=256, opt=opt)
    torch.testing.assert_close(torch.stack(result), torch.tensor([3., 4., 4., 5.], dtype=torch.float64), rtol=1e-6, atol=1e-6)
    grad = torch.autograd.grad(result[0], r.coefficient)[0]
    torch.testing.assert_close(grad, torch.ones_like(grad), atol=1e-6, rtol=1e-6)


# --- combined-function bends: the field has to solve Maxwell's equations in the curved frame (issue 64) ---------------
CURVED = {
    "k1": dict(k1=0.8), "k2": dict(k2=20.0), "k1+k2": dict(k1=-1.2, k2=15.0), "k3": dict(k3=300.0),
    "order 4": dict(multipoles=((4, 5000.0),)), "skew dipole": dict(skew_multipoles=((0, 0.02),)),
    "skew quad": dict(skew_multipoles=((1, 0.7),)),
    "skew sext": dict(skew_multipoles=((2, 15.0),)),
}


def bend_by_lorentz_force(start, length, angle, k1=0.0, k2=0.0, k3=0.0, multipoles=(), skew_multipoles=()):
    """Exit ``(x, px, y, py)`` and path length of a hard-edged bend body, independent of the tracker: ``dp/dl = u x b`` in
    Cartesian coordinates. ``b = grad(phi)`` with ``phi = sum_k phi_k(r) y^k / k!`` from Laplace's equation in cylindrical
    coordinates, ``phi_{k+2} = -(1/r) d/dr (r dphi_k/dr)``; each ``phi_k`` is a polynomial in ``r`` and ``1/r``, held as
    ``{power: coefficient}``. The mid-plane field is the input: ``by(r, 0)`` from the normal strengths and ``br(r, 0)``
    from the skew ones, in ``x = r - rho``."""
    h = angle / length
    rho = 1.0 / h
    phi = {0: {}, 1: {}}
    normal = [(0, h), (1, k1), (2, k2), (3, k3), *multipoles]
    for k, terms in ((1, normal), (0, [(n + 1, strength) for n, strength in skew_multipoles])):  # phi_0 integrates br
        for n, strength in terms:
            for m in range(n + 1):
                phi[k][m] = phi[k].get(m, 0.0) + strength / math.factorial(n) * math.comb(n, m) * (-rho) ** (n - m)
    for k in range(10):
        phi[k + 2] = {n - 2: -c * n * n for n, c in phi[k].items() if n}
    x, px, y, py, delta = start
    p = 1.0 + delta

    def rhs(azimuth, q):
        X, Y, Z = q[:3]
        r = math.hypot(X, Z)
        br = sum(c * n * r ** (n - 1) * Y**k / math.factorial(k) for k, f in phi.items() for n, c in f.items() if n)
        by = sum(c * r**n * Y ** (k - 1) / math.factorial(k - 1) for k, f in phi.items() if k for n, c in f.items())
        u = q[3:6] / p
        dl = r / (u[2] * X / r - u[0] * Z / r)  # path length per unit azimuth
        return [*(u * dl), *(np.cross(u, [br * X / r, by, br * Z / r]) * dl), dl]

    # at azimuth 0 the (x, y, s) axes are (X, Y, Z); the orbit curves towards -x
    q0 = [rho + x, y, 0.0, px, py, math.sqrt(p * p - px * px - py * py), 0.0]
    X, Y, Z, pX, pY, pZ, path = solve_ivp(rhs, (0.0, angle), q0, method="DOP853", rtol=3e-14, atol=1e-16).y[:, -1]
    radial = pX * math.cos(angle) + pZ * math.sin(angle)
    return [math.hypot(X, Z) - rho, radial, Y, pY], path


@pytest.mark.parametrize("exact_dipole", [True, False])
@pytest.mark.parametrize("strength", CURVED.values(), ids=CURVED)
def test_curved_multipole_bend_follows_the_lorentz_force(strength, exact_dipole):
    length, angle, energy, mc2 = 0.5, 0.4, 150e6, 0.51099895e6  # a tight bend, so that the curvature terms are large
    start = [0.0056, 0.0008, 0.008, -0.0012, 3e-3]
    exit_state, path = bend_by_lorentz_force(start, length, angle, **strength)
    state = torch.tensor([[*start[:4], 0.0, start[4]]], dtype=torch.float64)
    out = track_element(state, length, angle, strength.get("k1", 0.0), strength.get("k2", 0.0), 0.0, 0.0,
                        torch.tensor(energy, dtype=torch.float64), torch.tensor(mc2, dtype=torch.float64),
                        n_kicks=32, integration_order=6, edge1_effects=0, edge2_effects=0, exact_dipole=exact_dipole,
                        k3=strength.get("k3", 0.0), multipoles=strength.get("multipoles", ()),
                        skew_multipoles=strength.get("skew_multipoles", ()))[0]

    def beta(delta):
        p = math.sqrt((energy / mc2) ** 2 - 1) * (1 + delta)
        return p / math.sqrt(p * p + 1)

    tau = path / beta(start[4]) - length / beta(0.0)
    # What is left, below 2e-11 here, is the truncation of the field expansion; the straight-magnet field is off by 1e-9 to 1e-4.
    torch.testing.assert_close(out[:5], torch.tensor([*exit_state, tau], dtype=torch.float64), rtol=0, atol=5e-11)


@pytest.mark.parametrize("exact_dipole", [True, False])
@pytest.mark.parametrize("strength", CURVED.values(), ids=CURVED)
def test_curved_multipole_bend_is_symplectic(strength, exact_dipole):
    ring = RingMap([ElementSpec("B", "bend", 1.0, angle=0.2, **strength)], 3e9, device="cpu", dtype=torch.float64,
                   exact_dipole=exact_dipole)
    u = torch.tensor([.004, .0003, -.003, .0002, 0., .01], dtype=torch.float64)
    jac = torch.autograd.functional.jacobian(lambda a: ring.turn(a)[:4], u)[:, :4]
    J = torch.tensor([[0., 1, 0, 0], [-1., 0, 0, 0], [0., 0, 0, 1], [0., 0, -1., 0]], dtype=torch.float64)
    torch.testing.assert_close(jac.T @ J @ jac, J, atol=1e-12, rtol=0)


def test_curved_bend_strength_gradients_match_finite_difference():
    ring = RingMap([ElementSpec("B", "bend", 1.0, angle=0.2, k1=0.4, k2=3.0)], 3e9, device="cpu", dtype=torch.float64)
    state = torch.tensor([.004, .0003, -.006, .0002, 0., .01], dtype=torch.float64)
    values = torch.tensor([0.4, 3.0], dtype=torch.float64, requires_grad=True)

    def py(v):
        return ring.with_strengths(k1={"B": v[0]}, k2={"B": v[1]}).turn(state)[3]

    gradient = torch.autograd.grad(py(values), values)[0]
    step = 1e-5 * torch.eye(2, dtype=torch.float64)
    difference = torch.stack([(py(values.detach() + e) - py(values.detach() - e)) / 2e-5 for e in step])
    torch.testing.assert_close(gradient, difference, rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("path,tolerance", [("full", 1e-13), ("hybrid", 1e-9), ("warp", 1e-14)])
def test_curved_bend_fast_paths_match_torch(path, tolerance, monkeypatch):
    spec = [ElementSpec("B", "bend", 1.0, angle=0.2, k1=0.8, k2=20.0)]
    state = torch.tensor([[.004, .0003, -.006, .0002, 0., .01], [-.008, -.0001, .005, -.0003, 0., -.005]],
                         dtype=torch.float64)
    ring = RingMap(spec, 3e9, device="cpu", dtype=torch.float64)
    expected = ring.turn(state)
    if path == "warp":  # the CUDA ring kernel, on Warp's CPU backend
        wp = pytest.importorskip("warp")
        warp_kernels._ensure_init()
        monkeypatch.setattr(warp_kernels, "_launch_stream", lambda tensor: None)
        packed = ring_warp.pack(ring.params, torch.device("cpu"), torch.float64)
        with wp.ScopedDevice("cpu"):
            out = ring_warp.turn(state, packed, 3e9, ring.mc2_eV)
    else:
        out = RingMap(spec, 3e9, device="cpu", double_single=path).track(state, 1, aperture=(1.0, 1.0)).state
    # the curvature terms move these particles by 2e-5, far above each tolerance
    torch.testing.assert_close(out[:, :4], expected[:, :4], rtol=0, atol=tolerance)
