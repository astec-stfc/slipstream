"""The Warp whole-turn ring kernel against the torch element maps, on Warp's CPU backend so that it runs without a GPU.

``RingMap`` selects the kernel on CUDA only; here ``ring_warp.turn`` is called directly on CPU tensors. The reference is eager
torch in float64. A formula that is changed in ``elements.py`` has to be changed in ``ring_warp.py`` too: these tests see a miss.
"""
import pytest
import torch

wp = pytest.importorskip("warp")

from slipstream.tracking.native import ring_warp, warp_kernels  # noqa: E402
from slipstream.tracking.native.lattice_import import ElementSpec  # noqa: E402
from slipstream.tracking.native.ring import RingMap  # noqa: E402

ENERGY_EV = 150e6
ELEMENTS = {
    "drift": ElementSpec("D", "drift", 0.5),
    "quad": ElementSpec("Q", "quad", 0.3, k1=2.0),
    "sext": ElementSpec("S", "sext", 0.2, k2=40.0),
    "bend": ElementSpec("B", "bend", 1.0, angle=0.2, e1=0.1, e2=0.1, hgap=0.02),
    "combined_bend": ElementSpec("BQ", "bend", 1.0, angle=0.2, k1=0.4, k2=3.0),
    "misaligned_quad": ElementSpec("QM", "quad", 0.3, k1=-1.5, dx=1e-4, dy=-2e-4, tilt=2e-3),
    "misaligned_bend": ElementSpec("BM", "bend", 1.0, angle=0.2, e1=0.1, e2=0.1, hgap=0.02,
                                   dx=1e-3, dy=-5e-4, tilt=0.3),
    "displaced_negative_bend": ElementSpec("BN", "bend", 0.8, angle=-0.3, k1=0.4, dx=-2e-3),
}


@pytest.fixture
def cpu_warp(monkeypatch):
    warp_kernels._ensure_init()
    monkeypatch.setattr(warp_kernels, "_launch_stream", lambda tensor: None)  # a CUDA stream has no meaning on the CPU
    with wp.ScopedDevice("cpu"):
        yield


def particles():
    g = torch.Generator().manual_seed(1)
    scale = torch.tensor([1e-4, 2e-5, 1e-4, 2e-5, 0.0, 1e-3], dtype=torch.float64)  # tau starts at zero: the output is its change
    return torch.randn(4096, 6, dtype=torch.float64, generator=g) * scale


def one_turn(name, exact_dipole, dtype):
    """``(warp, torch eager in the same dtype, torch eager float64)`` states after one element."""
    def ring(use_dtype):
        return RingMap([ELEMENTS[name]], ENERGY_EV, device="cpu", dtype=use_dtype, n_kicks=4, n_kicks_bend=8,
                       exact_dipole=exact_dipole)

    state, typed = particles(), ring(dtype)
    packed = ring_warp.pack(typed.params, torch.device("cpu"), dtype)
    assert packed is not None, "the Warp kernel does not take this element"
    return (ring_warp.turn(state.to(dtype), packed, ENERGY_EV, typed.mc2_eV).double(),
            typed.turn(state.to(dtype), eager=True).double(),
            ring(torch.float64).turn(state, eager=True))


CASES = [(name, exact) for name in ELEMENTS for exact in (True, False) if exact or "bend" in name]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("name,exact_dipole", CASES)
def test_warp_ring_kernel_matches_torch_except_tau(cpu_warp, name, exact_dipole, dtype):
    out, torch_same, ref = one_turn(name, exact_dipole, dtype)
    columns = [0, 1, 2, 3, 5]

    def error(state):
        return (state - ref)[:, columns].abs().amax(0) / ref[:, columns].abs().amax(0)

    if dtype == torch.float64:
        assert error(out).max() < 1e-12
    else:  # float32 bends lose some digits on either path, so the kernel is held to what torch achieves
        assert (error(out) <= 2 * error(torch_same) + 1e-6).all()


@pytest.mark.parametrize("name,exact_dipole", CASES)
def test_warp_ring_kernel_float64_tau(cpu_warp, name, exact_dipole):
    out, _, ref = one_turn(name, exact_dipole, torch.float64)
    torch.testing.assert_close(out[:, 4], ref[:, 4], rtol=0, atol=1e-13)


@pytest.mark.parametrize("name,exact_dipole", CASES)
def test_warp_ring_kernel_float32_tau_is_as_accurate_as_torch(cpu_warp, name, exact_dipole):
    out, torch32, ref = one_turn(name, exact_dipole, torch.float32)

    def rms_error(state):
        return (state[:, 4] - ref[:, 4]).pow(2).mean().sqrt()

    assert rms_error(out) < 10 * rms_error(torch32) + 1e-12
