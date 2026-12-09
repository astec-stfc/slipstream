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

AMPERE_TOL = 0.1  # largest on-axis mismatch of an RF map's B against its E, as a fraction of the peak (3D: of the gain)
PHASOR_DATASETS = tuple(c + p for c in ("Ex", "Ey", "Ez", "Bx", "By", "Bz") for p in ("Re", "Im"))
AXIS_FLOOR = 1e-2  # smallest on-axis peak, as a fraction of the map's largest value, to scale from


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


def _axis_weights(nodes) -> tuple[list, list]:
    """``(value, slope)`` at 0 of a function sampled at ``nodes``, each a list of ``(index, weight)``. A node on 0 gives
    its own value and the slope across its two neighbours; with none, the linear interpolation between the two nodes
    around 0 and the slope between them."""
    i = int(np.searchsorted(nodes, 0.0))
    if i < len(nodes) and nodes[i] == 0.0:
        if not 0 < i < len(nodes) - 1:
            raise ValueError("field map: the axis x = y = 0 must lie inside the grid, not on its edge")
        h = nodes[i + 1] - nodes[i - 1]
        return [(i, 1.0)], [(i - 1, -1.0 / h), (i + 1, 1.0 / h)]
    if not 0 < i < len(nodes):
        raise ValueError("field map: the axis x = y = 0 must lie inside the grid")
    h = nodes[i] - nodes[i - 1]
    return [(i - 1, 1.0 + nodes[i - 1] / h), (i, -nodes[i - 1] / h)], [(i - 1, -1.0 / h), (i, 1.0 / h)]


def _on_axis(f, wx, wy):
    """The values along z of ``f`` (x, y, z array) under the weights ``wx`` and ``wy`` of :func:`_axis_weights`."""
    return sum(a * b * f[i, j] for i, a in wx for j, b in wy)


class GridFieldMap:
    """Common part of :class:`FieldMap2D` and :class:`FieldMap3D`. A map with ``frequency_hz`` is an RF field: a
    standing wave, ``E cos(omega t + phase)`` and ``B sin(omega t + phase)``, or, with complex components, the phasor
    ``Re[(E, B) exp(i (omega t + phase))]``. Without a frequency it is a static magnetic field."""

    def _setup(self, axes, columns, fields, z_nodes, reference, component, e_max_V_per_m, b_max_T, frequency_hz,
               phase_rad, z_offset, device, dtype, phasor=False):
        """``reference`` is the on-axis profile the amplitude is set from: ``Bz`` of a static map, the largest on-axis
        component of E (named ``component``) of an RF map, complex for a phasor map."""
        device, dtype = _default_device_dtype(device, dtype)
        self.omega = 2.0 * math.pi * frequency_hz
        self.phase_rad = phase_rad
        self.z_offset = z_offset
        self.component, self.phasor = component, phasor
        peak = e_max_V_per_m if frequency_hz else b_max_T
        if peak is None:
            raise ValueError("field map: an RF map needs e_max_V_per_m and a static magnetic map needs b_max_T")
        largest = max(np.abs(v).max() for k, v in fields.items() if k[0] == ("E" if frequency_hz else "B"))
        magnitude = np.abs(reference).max()
        if not magnitude > AXIS_FLOOR * largest:  # noise there would be scaled up to the amplitude
            raise ValueError("field map: no field on the axis to scale the amplitude from")
        self.map = OnAxisFieldMap(z_nodes, np.real(reference), n_samples=len(z_nodes), device=device, dtype=dtype)
        self.map_imag = (OnAxisFieldMap(z_nodes, np.imag(reference), n_samples=len(z_nodes), device=device, dtype=dtype)
                         if phasor else None)
        # a longitudinal map keeps the sign of its largest lobe; a phasor, or a transverse field, has no sign to keep
        self.scale = peak / magnitude if phasor or component not in ("Ez", "Bz") else _scale_to_peak(self.map.f, peak)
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
                   torch.as_tensor(self.scale, dtype=self.table.dtype, **like), self.z_offset, self.phasor,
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
            raise NotImplementedError("field map: a static map holds Br and Bz only (an RF map needs frequency_hz)")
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
        self._setup((z_nodes, r_nodes), columns, f, z_nodes, (f["Ez"] if frequency_hz else f["Bz"])[:, 0],
                    "Ez" if frequency_hz else "Bz", e_max_V_per_m, b_max_T, frequency_hz, phase_rad, z_offset, device,
                    dtype)
        if frequency_hz:
            self._check_ampere(2.0 * columns[3][:, 0], f["Ez"][:, 0])


class FieldMap3D(GridFieldMap):
    """A Cartesian map: one value per ``(x, y, z)`` point, with the axis ``x = y = 0`` on a node or between two.
    A component given as a complex array makes the map a phasor map: every component is then a complex amplitude,
    ``E = Re[E_c exp(i (omega t + phase))]`` (a real component of a standing-wave map is the coefficient of ``cos`` for
    E and of ``sin`` for B)."""

    def __init__(self, x, y, z, *, Ex=None, Ey=None, Ez=None, Bx=None, By=None, Bz=None, e_max_V_per_m=None,
                 b_max_T=None, frequency_hz=0.0, phase_rad=0.0, z_offset=0.0, device=None, dtype=None):
        names = ("Ex", "Ey", "Ez", "Bx", "By", "Bz")
        given = {k: np.asarray(v) for k, v in zip(names, (Ex, Ey, Ez, Bx, By, Bz)) if v is not None}
        phasor = any(np.iscomplexobj(v) for v in given.values())
        if not frequency_hz and (phasor or Ex is not None or Ey is not None or Ez is not None):
            raise NotImplementedError("field map: a static map holds Bx, By and Bz only (an RF map needs frequency_hz)")
        parts = {k + p: {"Re": np.real, "Im": np.imag}[p](v) for k, v in given.items() for p in (("Re", "Im") if phasor else ("Re",))}
        (x_nodes, y_nodes, z_nodes), grids = _grid({"x": x, "y": y, "z": z}, parts)
        shape = (len(x_nodes), len(y_nodes), len(z_nodes))
        f = {k: grids.get(k + "Re", np.zeros(shape)) + (1j * grids.get(k + "Im", np.zeros(shape)) if phasor else 0.0)
             for k in names}
        wx, wy = _axis_weights(x_nodes)[0], _axis_weights(y_nodes)[0]
        reference, component = f["Bz"], "Bz"
        if frequency_hz:
            component = max(("Ex", "Ey", "Ez"), key=lambda k: np.abs(_on_axis(f[k], wx, wy)).max())
            reference = f[component]
        columns = [f[k].real for k in names] + ([f[k].imag for k in names] if phasor else [])
        self._setup((x_nodes, y_nodes, z_nodes), columns, f, z_nodes, _on_axis(reference, wx, wy), component,
                    e_max_V_per_m, b_max_T, frequency_hz, phase_rad, z_offset, device, dtype, phasor=phasor)
        if frequency_hz:
            self._check_axis(f, x_nodes, y_nodes, z_nodes, phasor)

    def _check_axis(self, f, x_nodes, y_nodes, z_nodes, phasor):
        """``curl B = (i omega / c^2) E`` along the axis, all three components, as the least-squares gain of curl B on
        E, which must be 1: catches B in the wrong unit, sign or normalisation, and is not thrown by the local errors of a
        field solver (15 % of the peak on a 1 mm mesh), which cancel in the sum. A real B is the coefficient of ``sin``,
        so its phasor is ``-i B``."""
        (vx, dx), (vy, dy) = _axis_weights(x_nodes), _axis_weights(y_nodes)
        b = {k: f[k] if phasor else -1j * f[k] for k in ("Bx", "By", "Bz")}
        bx, by = (_on_axis(b[k], vx, vy) for k in ("Bx", "By"))
        curl = (_on_axis(b["Bz"], vx, dy) - np.gradient(by, z_nodes, edge_order=2),
                np.gradient(bx, z_nodes, edge_order=2) - _on_axis(b["Bz"], dx, vy),
                _on_axis(b["By"], dx, vy) - _on_axis(b["Bx"], vx, dy))
        expected = [1j * self.omega / C_LIGHT**2 * _on_axis(f[k], vx, vy) for k in ("Ex", "Ey", "Ez")]
        gain = sum(np.vdot(e, c) for c, e in zip(curl, expected)) / sum(np.vdot(e, e).real for e in expected)
        if abs(gain - 1.0) > AMPERE_TOL:
            raise ValueError(
                f"field map: B does not match E on the axis (curl B is {gain:.3g} of i omega E / c^2, not 1). An RF map "
                "needs B in tesla for E in V/m; a real map has E as the coefficient of cos(omega t) and B of "
                "sin(omega t), a complex one has both as complex amplitudes"
            )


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
    ndim, table, origin, step, shape, scale, z_offset, phasor = payload[:8]
    xl, yl, zl = (x, y, z) if place is None else to_local3(x, y, z, place)
    if ndim == 2:
        r = torch.sqrt(xl * xl + yl * yl + 1e-30)  # the offset keeps the gradient finite on the axis
        er_r, ez, br_r, bphi_r, bz = _interpolate((zl - z_offset, r), origin, step, shape, table)
        e = (er_r * xl, er_r * yl, ez)
        b = (br_r * xl - bphi_r * yl, br_r * yl + bphi_r * xl, bz)
    else:
        values = _interpolate((xl, yl, zl - z_offset), origin, step, shape, table)
        if phasor:  # Re[(re + i im) exp(i angle)], e_factor = cos(angle) and b_factor = sin(angle)
            values = tuple(e_factor * re - b_factor * im for re, im in zip(values[:6], values[6:]))
            e_factor = b_factor = 1.0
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
    if kind == "3DElectroDynamic" and any(name in data for name in PHASOR_DATASETS):  # complex amplitudes
        missing = [name for name in coords + PHASOR_DATASETS if name not in data]
        if missing:
            raise ValueError(f"{path}: a complex {kind} map lacks the datasets {missing}")
        return cls(*(data[c] for c in coords), e_max_V_per_m=e_max_V_per_m, b_max_T=b_max_T, frequency_hz=frequency_hz,
                   **{c: data[c + "Re"] + 1j * data[c + "Im"] for c in ("Ex", "Ey", "Ez", "Bx", "By", "Bz")}, **kwargs)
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
