"""Linearizes actual native per-element transport using autograd, solves periodic per-plane Twiss and
dispersion and propagates element-local values. See docs/modules/tracking/native/optics.md."""
from __future__ import annotations

import functools
import math
import warnings

import numpy as np
import torch

from ...lattice.twiss_table import TwissTable
from .elements import track_element
from .lattice_import import ElementSpec, slice_count


@functools.lru_cache(maxsize=None)
def _element_R(
    length: float, angle: float, k1: float, k2: float, e1: float, e2: float,
    energy_eV: float, mc2_eV: float, n_kicks: int, integration_order: int = 4,
    hgap: float = 0.0, fint: float = 0.5, edge_order: int = 1,
    edge1_effects: int = 1, edge2_effects: int = 1, tilt: float = 0.0, k3: float = 0.0,
    multipoles: tuple = (), skew_multipoles: tuple = (), integrated_multipoles: tuple = (),
) -> torch.Tensor:
    """Compute element R; see the module documentation for details."""
    dtype = torch.float64

    def f(state6: torch.Tensor) -> torch.Tensor:
        return track_element(
            state6.unsqueeze(0), length, angle, k1, k2, e1, e2, energy_eV, mc2_eV,
            n_kicks=n_kicks, integration_order=integration_order,
            hgap=hgap, fint=fint, edge_order=edge_order,
            edge1_effects=edge1_effects, edge2_effects=edge2_effects, tilt=tilt, k3=k3,
            multipoles=multipoles, skew_multipoles=skew_multipoles, integrated_multipoles=integrated_multipoles,
        ).squeeze(0)

    x0 = torch.zeros(6, dtype=dtype)
    return torch.autograd.functional.jacobian(f, x0)


# Largest x-y block of one element's matrix that the uncoupled periodic solution ignores quietly (the limit of ``linac_twiss_table``,
# which passes a roll written as 1.5708) and the largest it ignores at all. Coupling enters beta at second order: 0.05 is about 0.3 %.
_COUPLING_QUIET = 1e-5
_COUPLING_LIMIT = 0.05


def _propagate_twiss(beta0: float, alpha0: float, R: torch.Tensor) -> tuple[float, float]:
    """Compute propagate twiss; see the module documentation for details."""
    gamma0 = (1.0 + alpha0 * alpha0) / beta0
    R11, R12, R21, R22 = (R[0, 0].item(), R[0, 1].item(), R[1, 0].item(), R[1, 1].item())
    beta1 = R11 * R11 * beta0 - 2.0 * R11 * R12 * alpha0 + R12 * R12 * gamma0
    alpha1 = -R11 * R21 * beta0 + (R11 * R22 + R12 * R21) * alpha0 - R12 * R22 * gamma0
    return beta1, alpha1


def _periodic_plane(Rblock: torch.Tensor, rcol: torch.Tensor) -> tuple[float, float, torch.Tensor, float]:
    """Compute periodic plane; see the module documentation for details."""
    cos_mu = ((Rblock[0, 0] + Rblock[1, 1]) / 2).clamp(-1, 1)
    mu = torch.arccos(cos_mu)
    sin_mu = torch.sin(mu)
    beta = (Rblock[0, 1] / sin_mu).item()
    alpha = ((Rblock[0, 0] - Rblock[1, 1]) / (2 * sin_mu)).item()
    D = torch.linalg.solve(torch.eye(2, dtype=torch.float64) - Rblock, rcol)
    Q_frac = (mu / (2 * math.pi)).item()
    return beta, alpha, D, Q_frac


def periodic_twiss_table(
    specs: list[ElementSpec], energy_eV: float, mc2_eV: float, n_kicks: int = 16, n_kicks_bend: int = 64,
    integration_order: int = 4, n_kicks_quad: int | None = None, n_kicks_sext: int | None = None,
) -> tuple[TwissTable, float, float]:
    """Compute periodic twiss table; see the module documentation for details. Each element's ``tilt`` and its ``multipoles``,
    ``skew_multipoles`` and ``integrated_multipoles`` are included. The solution is uncoupled: coupling above ``0.05`` in an element's
    matrix raises ``NotImplementedError``, and a smaller one (small roll errors) is ignored with a warning."""
    Rs = [
        _element_R(
            s.length, s.angle, s.k1, s.k2, s.e1, s.e2, energy_eV, mc2_eV,
            slice_count(s, n_kicks, n_kicks_bend, n_kicks_quad, n_kicks_sext), integration_order,
            s.hgap, s.fint, s.edge_order, s.edge1_effects, s.edge2_effects,
            s.tilt, s.k3, s.multipoles, s.skew_multipoles, s.integrated_multipoles,
        )
        for s in specs
    ]
    coupling, name = max(
        ((max(R[0:2, 2:4].abs().max(), R[2:4, 0:2].abs().max()).item(), s.name) for s, R in zip(specs, Rs)), default=(0.0, ""),
    )
    if coupling > _COUPLING_LIMIT:
        raise NotImplementedError(
            f"{name}: couples x and y by {coupling:.3g} (a skew term or a roll that is not a multiple of 90 degrees), "
            f"more than the {_COUPLING_LIMIT} the uncoupled periodic solution can ignore"
        )
    if coupling > _COUPLING_QUIET:
        warnings.warn(
            f"periodic_twiss_table ignores x-y coupling (largest {coupling:.2g}, element {name}); beta and dispersion are the uncoupled values",
            stacklevel=2,
        )
    M = torch.eye(6, dtype=torch.float64)
    for R in Rs:
        M = R @ M

    beta_x0, alpha_x0, D_x0, Qx_frac = _periodic_plane(M[0:2, 0:2], M[0:2, 5])
    beta_y0, alpha_y0, D_y0, Qy_frac = _periodic_plane(M[2:4, 2:4], M[2:4, 5])

    n = len(specs)
    s_m = np.zeros(n)
    length_m = np.array([s.length for s in specs])
    beta_x = np.zeros(n)
    alpha_x = np.zeros(n)
    D_x = np.zeros(n)
    Dp_x = np.zeros(n)
    beta_y = np.zeros(n)
    alpha_y = np.zeros(n)
    D_y = np.zeros(n)
    Dp_y = np.zeros(n)

    bx, ax = beta_x0, alpha_x0
    by, ay = beta_y0, alpha_y0
    dx, dy = D_x0.clone(), D_y0.clone()
    s = 0.0
    for i, (spec, R) in enumerate(zip(specs, Rs)):
        s_m[i] = s
        beta_x[i], alpha_x[i], D_x[i], Dp_x[i] = bx, ax, dx[0].item(), dx[1].item()
        beta_y[i], alpha_y[i], D_y[i], Dp_y[i] = by, ay, dy[0].item(), dy[1].item()

        bx, ax = _propagate_twiss(bx, ax, R[0:2, 0:2])
        by, ay = _propagate_twiss(by, ay, R[2:4, 2:4])
        dx = R[0:2, 0:2] @ dx + R[0:2, 5]
        dy = R[2:4, 2:4] @ dy + R[2:4, 5]
        s += spec.length

    table = TwissTable(
        s_m=s_m, length_m=length_m, beta_x_m=beta_x, alpha_x=alpha_x, D_x_m=D_x, Dp_x=Dp_x,
        beta_y_m=beta_y, alpha_y=alpha_y, D_y_m=D_y, Dp_y=Dp_y,
    )
    return table, Qx_frac, Qy_frac

