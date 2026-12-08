"""Field maps on uniform grids, axisymmetric ``(r, z)`` or Cartesian ``(x, y, z)``, interpolated linearly. See
docs/modules/tracking/native/fieldmaps.md."""
from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
import torch

from ...constants import C_LIGHT
from .fields import OnAxisFieldMap, _default_device_dtype, _scale_to_peak
from .magnets import to_lab3, to_local3

AMPERE_TOL = 0.1  # largest on-axis mismatch of an RF map's B against its E, as a fraction of the peak
AXIS_FLOOR = 1e-2  # smallest on-axis longitudinal peak, as a fraction of the map's largest value, to scale from


def _grid(coords: dict, fields: dict) -> tuple[list, dict]:
    """Point lists, in any order, as ``(axis nodes, {name: array with one dimension per axis})``."""
    axes, index = [], []
    for name, values in coords.items():
        nodes, inverse = np.unique(np.asarray(values, dtype=float).ravel().round(9), return_inverse=True)
        steps = np.diff(nodes)
        if len(nodes) < 3 or not np.allclose(steps, steps.mean(), rtol=1e-3, atol=0.0):
            raise ValueError(f"field map: {name} must be a uniform grid of at least three nodes")
        if name != "z":
            nodes[np.abs(nodes) < 1e-4 * steps.mean()] = 0.0  # the axis node, stored in float32 say
        axes.append(nodes)
        index.append(inverse.ravel())
    shape = tuple(len(a) for a in axes)
    flat = np.ravel_multi_index(index, shape)
    if len(flat) != math.prod(shape) or len(np.unique(flat)) != len(flat):
        raise ValueError(f"field map: {len(flat)} points do not fill the {shape} grid once each")
    out = {}
    for name, values in fields.items():
        values = np.asarray(values, dtype=float).ravel()
        if len(values) != len(flat) or not np.isfinite(values).all():
            raise ValueError(f"field map: {name} must hold one finite value per grid point")
        array = np.empty(len(flat))
        array[flat] = values
        out[name] = array.reshape(shape)
    return axes, out


class GridFieldMap:
    """Common part of :class:`FieldMap2D` and :class:`FieldMap3D`. A map with ``frequency_hz`` is a standing-wave RF
    field, ``E cos(omega t + phase)`` and ``B sin(omega t + phase)``; without one it is a static magnetic field."""

    def _setup(self, axes, columns, fields, z_nodes, on_axis_ez, on_axis_bz, e_max_V_per_m, b_max_T, frequency_hz,
               phase_rad, z_offset, device, dtype):
        device, dtype = _default_device_dtype(device, dtype)
        self.omega = 2.0 * math.pi * frequency_hz
        self.phase_rad = phase_rad
        self.z_offset = z_offset
        peak, reference = (e_max_V_per_m, on_axis_ez) if frequency_hz else (b_max_T, on_axis_bz)
        if peak is None:
            raise ValueError("field map: an RF map needs e_max_V_per_m and a static magnetic map needs b_max_T")
        largest = max(np.abs(v).max() for k, v in fields.items() if k[0] == ("E" if frequency_hz else "B"))
        if not np.abs(reference).max() > AXIS_FLOOR * largest:  # noise there would be scaled up to the amplitude
            raise ValueError("field map: no longitudinal field on the axis to scale the amplitude from")
        self.map = OnAxisFieldMap(z_nodes, reference, n_samples=len(z_nodes), device=device, dtype=dtype)
        self.scale = _scale_to_peak(self.map.f, peak)
        self.table = torch.as_tensor(np.stack([c.ravel() for c in columns], axis=1), device=device, dtype=dtype)
        self.origin = tuple(float(a[0]) for a in axes)
        self.step = tuple(float((a[-1] - a[0]) / (len(a) - 1)) for a in axes)
        self.shape = tuple(len(a) for a in axes)

    def _check_ampere(self, on_axis_curl_b, on_axis_ez):
        """``curl B = -(omega / c^2) E`` along the axis: catches B in the wrong unit, sign or normalisation."""
        expected = -self.omega / C_LIGHT**2 * on_axis_ez
        mismatch = np.abs(on_axis_curl_b - expected).max() / np.abs(expected).max()
        if mismatch > AMPERE_TOL:
            raise ValueError(
                f"field map: B does not match E on the axis (mismatch {mismatch:.2g} of the peak). An RF map needs B in "
                "tesla for E in V/m, as the coefficient of sin(omega t) when E is the coefficient of cos(omega t): "
                "near the axis B_phi = -omega r E_z / (2 c^2)"
            )

    def element(self, place=None) -> tuple:
        """The ``("grid", place, payload)`` entry the injector's field kernel takes."""
        like = dict(device=self.table.device)
        payload = (len(self.shape), self.table, self.origin, self.step, self.shape,
                   torch.as_tensor(self.scale, dtype=self.table.dtype, **like), self.z_offset,
                   self.omega, torch.as_tensor(self.phase_rad, dtype=torch.float64, **like))
        return ("grid", place, payload)

    def axial_table(self) -> tuple:
        """Scaled on-axis ``(f, df, d2f, z0, dz, n, zend)``, the form of a 1D solenoid's table."""
        m = self.map
        z0 = m.z0 + self.z_offset
        return (m.f * self.scale, m.df * self.scale, m.d2f * self.scale, z0, m.dz, m.n, z0 + m.dz * (m.n - 1))

    def __call__(self, x, y, z, t=0.0):
        """``(Ex, Ey, Ez, Bx, By, Bz)`` at particle positions and time ``t``."""
        e_factor = b_factor = 1.0
        if self.omega:
            phase = self.omega * torch.as_tensor(t, dtype=torch.float64, device=x.device) + self.phase_rad
            e_factor, b_factor = torch.cos(phase).to(x.dtype), torch.sin(phase).to(x.dtype)
        return grid_field(x, y, z, None, self.element()[2], e_factor, b_factor)


class FieldMap2D(GridFieldMap):
    """An axisymmetric map: one value per ``(r, z)`` point, ``r`` from zero. Components not given are zero."""

    def __init__(self, r, z, *, Er=None, Ez=None, Br=None, Bphi=None, Bz=None, e_max_V_per_m=None, b_max_T=None,
                 frequency_hz=0.0, phase_rad=0.0, z_offset=0.0, device=None, dtype=None):
        given = {k: v for k, v in dict(Er=Er, Ez=Ez, Br=Br, Bphi=Bphi, Bz=Bz).items() if v is not None}
        if not frequency_hz and (Er is not None or Ez is not None or Bphi is not None):
            raise NotImplementedError("field map: a static map holds Br and Bz only")
        (z_nodes, r_nodes), f = _grid({"z": z, "r": r}, given)
        if r_nodes[0] != 0.0:
            raise ValueError("field map: r must start on the axis, r = 0")
        f = {k: f.get(k, np.zeros((len(z_nodes), len(r_nodes)))) for k in ("Er", "Ez", "Br", "Bphi", "Bz")}

        def over_r(name):  # even in r, so extrapolated to the axis from the first two radii
            if np.abs(f[name][:, 0]).max() > 1e-3 * np.abs(f[name]).max():
                raise ValueError(f"field map: {name} must vanish on the axis")
            g = np.empty_like(f[name])
            g[:, 1:] = f[name][:, 1:] / r_nodes[1:]
            g[:, 0] = (4.0 * g[:, 1] - g[:, 2]) / 3.0
            return g

        columns = [over_r("Er"), f["Ez"], over_r("Br"), over_r("Bphi"), f["Bz"]]
        self._setup((z_nodes, r_nodes), columns, f, z_nodes, f["Ez"][:, 0], f["Bz"][:, 0], e_max_V_per_m, b_max_T,
                    frequency_hz, phase_rad, z_offset, device, dtype)
        if frequency_hz:
            self._check_ampere(2.0 * columns[3][:, 0], f["Ez"][:, 0])


class FieldMap3D(GridFieldMap):
    """A Cartesian map: one value per ``(x, y, z)`` point, with a node line on the axis ``x = y = 0``."""

    def __init__(self, x, y, z, *, Ex=None, Ey=None, Ez=None, Bx=None, By=None, Bz=None, e_max_V_per_m=None,
                 b_max_T=None, frequency_hz=0.0, phase_rad=0.0, z_offset=0.0, device=None, dtype=None):
        names = ("Ex", "Ey", "Ez", "Bx", "By", "Bz")
        given = {k: v for k, v in zip(names, (Ex, Ey, Ez, Bx, By, Bz)) if v is not None}
        if not frequency_hz and (Ex is not None or Ey is not None or Ez is not None):
            raise NotImplementedError("field map: a static map holds Bx, By and Bz only")
        (x_nodes, y_nodes, z_nodes), f = _grid({"x": x, "y": y, "z": z}, given)
        f = {k: f.get(k, np.zeros((len(x_nodes), len(y_nodes), len(z_nodes)))) for k in names}
        i, j = (int(np.argmin(np.abs(a))) for a in (x_nodes, y_nodes))
        if x_nodes[i] != 0.0 or y_nodes[j] != 0.0 or not (0 < i < len(x_nodes) - 1 and 0 < j < len(y_nodes) - 1):
            raise ValueError("field map: x = 0 and y = 0 must be interior grid nodes")
        self._setup((x_nodes, y_nodes, z_nodes), [f[k] for k in names], f, z_nodes, f["Ez"][i, j], f["Bz"][i, j],
                    e_max_V_per_m, b_max_T, frequency_hz, phase_rad, z_offset, device, dtype)
        if frequency_hz:
            curl = ((f["By"][i + 1, j] - f["By"][i - 1, j]) / (x_nodes[i + 1] - x_nodes[i - 1])
                    - (f["Bx"][i, j + 1] - f["Bx"][i, j - 1]) / (y_nodes[j + 1] - y_nodes[j - 1]))
            self._check_ampere(curl, f["Ez"][i, j])


def _interpolate(coords, origin, step, shape, table):
    """Multilinear interpolation of ``table`` (points x components) at one tensor per axis, zero outside the grid."""
    index, stride, corners, inside = 0, 1, [(0, 1.0)], True
    for u, u0, du, n in reversed(list(zip(coords, origin, step, shape))):
        ui = (u - u0) / du
        i = torch.clamp(ui.floor().long(), 0, n - 2)
        fr = (ui - i).clamp(0.0, 1.0)
        inside = (ui >= 0.0) & (ui <= n - 1) & inside
        index = index + i * stride
        corners = [(o + k * stride, w * (fr if k else 1.0 - fr)) for o, w in corners for k in (0, 1)]
        stride *= n
    value = sum(w[:, None] * table[index + o] for o, w in corners)
    return torch.where(inside[:, None], value, 0.0).unbind(1)


def grid_field(x, y, z, place, payload, e_factor, b_factor):
    """Lab-frame ``(Ex, Ey, Ez, Bx, By, Bz)`` of one map element, with its RF time factors."""
    ndim, table, origin, step, shape, scale, z_offset = payload[:7]
    xl, yl, zl = (x, y, z) if place is None else to_local3(x, y, z, place)
    if ndim == 2:
        r = torch.sqrt(xl * xl + yl * yl + 1e-30)  # the offset keeps the gradient finite on the axis
        er_r, ez, br_r, bphi_r, bz = _interpolate((zl - z_offset, r), origin, step, shape, table)
        e = (er_r * xl, er_r * yl, ez)
        b = (br_r * xl - bphi_r * yl, br_r * yl + bphi_r * xl, bz)
    else:
        values = _interpolate((xl, yl, zl - z_offset), origin, step, shape, table)
        e, b = values[:3], values[3:]
    e = tuple(v * scale * e_factor for v in e)
    b = tuple(v * scale * b_factor for v in b)
    if place is not None:
        e, b = to_lab3(*e, place), to_lab3(*b, place)
    return (*e, *b)


def field_map_from_hdf5(path: str | Path, *, e_max_V_per_m=None, b_max_T=None, frequency_hz=0.0,
                        **kwargs) -> GridFieldMap:
    """A 2D or 3D map from an HDF5 file in LAURA's layout: a ``type`` attribute and one flat dataset per coordinate
    (m) and component (V/m, T), one value per grid point."""
    with h5py.File(path, "r") as h:
        kind, cavity = (v.decode() if isinstance(v, bytes) else v
                        for v in (h.attrs.get("type"), h.attrs.get("cavity_type")))
        data = {name: h[name][()] for name in h}
        for name in ("x", "y", "z", "r"):
            units = h[name].attrs.get("units", "m") if name in h else "m"
            if (units.decode() if isinstance(units, bytes) else units) != "m":
                raise ValueError(f"{path}: coordinate {name} is in {units!r}, expected metres")
    if kind not in ("2DMagnetoStatic", "2DElectroDynamic", "3DMagnetoStatic", "3DElectroDynamic"):
        raise NotImplementedError(f"{path}: field map type {kind!r} is not supported")
    rf = kind.endswith("ElectroDynamic")
    if rf and cavity not in (None, "StandingWave"):
        raise NotImplementedError(f"{path}: only standing-wave 2D and 3D RF maps are supported, not {cavity!r}")
    if rf and not frequency_hz:
        raise ValueError(f"{path}: an RF map needs frequency_hz")
    if kind == "2DElectroDynamic" and "Bphi" not in data and "Br" in data:
        data["Bphi"] = data.pop("Br")  # LAURA's name for the azimuthal field of an RF map
    cls, coords = (FieldMap2D, ("r", "z")) if kind[0] == "2" else (FieldMap3D, ("x", "y", "z"))
    if kind[0] == "2":
        components = ("Er", "Ez", "Bphi") if rf else ("Br", "Bz")
    else:
        components = ("Ex", "Ey", "Ez", "Bx", "By", "Bz") if rf else ("Bx", "By", "Bz")
    missing = [name for name in coords + components if name not in data]
    if missing:
        raise ValueError(f"{path}: {kind} map lacks the datasets {missing}")
    # any other non-zero field in the file goes to the class too, which tracks or refuses it (a 2D map's Ex is |E|)
    known = ("Er", "Ez", "Br", "Bphi", "Bz") if kind[0] == "2" else ("Ex", "Ey", "Ez", "Bx", "By", "Bz")
    components = [name for name in known if name in components or (name in data and np.any(data[name]))]
    return cls(*(data[c] for c in coords), **{c: data[c] for c in components},
               e_max_V_per_m=e_max_V_per_m, b_max_T=b_max_T, frequency_hz=frequency_hz if rf else 0.0, **kwargs)
