"""2D and 3D field maps against exact solutions: a current loop (elliptic integrals), a TM010 pillbox, and linear fields."""
import math
import shutil

import h5py
import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.special import ellipe, ellipk, j0, j1

from slipstream.constants import C_LIGHT, E_CHARGE_C
from slipstream.tracking.native.fieldmaps import FieldMap2D, FieldMap3D, field_map_from_hdf5
from slipstream.tracking.native.injector import Cavity, Injector, Solenoid, SpaceChargeSettings

ELECTRON_MASS_KG = 9.1093837015e-31
QM = -E_CHARGE_C / ELECTRON_MASS_KG
LOOP_A, LOOP_B0 = 0.05, 0.3  # current-loop radius (m) and field at its centre (T)
PILL_R, PILL_L, PILL_E0 = 0.04, 0.05, 30e6
PILL_OMEGA = 2.404825557695773 * C_LIGHT / PILL_R


def loop_field(r, z):
    """Exact ``(Br, Bz, A_phi)`` of a current loop at z = 0."""
    r, z = np.broadcast_arrays(np.asarray(r, float), np.asarray(z, float))
    mu0_i = 2.0 * LOOP_A * LOOP_B0
    safe = np.where(r > 1e-9, r, 1e-9)
    far = (LOOP_A + safe) ** 2 + z**2
    near = (LOOP_A - safe) ** 2 + z**2
    m = 4.0 * LOOP_A * safe / far
    k, e = ellipk(m), ellipe(m)
    bz = mu0_i / (2.0 * math.pi * np.sqrt(far)) * (k + (LOOP_A**2 - safe**2 - z**2) / near * e)
    br = mu0_i * z / (2.0 * math.pi * safe * np.sqrt(far)) * (-k + (LOOP_A**2 + safe**2 + z**2) / near * e)
    aphi = mu0_i / (math.pi * np.sqrt(m)) * np.sqrt(LOOP_A / safe) * ((1.0 - 0.5 * m) * k - e)
    on_axis = r <= 1e-9
    return np.where(on_axis, 0.0, br), bz, np.where(on_axis, 0.0, aphi)


def loop_points(dr=1e-3, dz=2e-3, r_max=0.02, z_max=0.2):
    r, z = np.meshgrid(np.arange(0, r_max + dr / 2, dr), np.arange(-z_max, z_max + dz / 2, dz))
    br, bz, _ = loop_field(r, z)
    return dict(r=r.ravel(), z=z.ravel(), Br=br.ravel(), Bz=bz.ravel())


def pillbox_points(dr=5e-4, dz=1e-3, r_max=0.02):
    r, z = np.meshgrid(np.arange(0, r_max + dr / 2, dr), np.arange(0, PILL_L + dz / 2, dz))
    k = PILL_OMEGA / C_LIGHT
    return dict(r=r.ravel(), z=z.ravel(), Er=np.zeros(r.size), Ez=(PILL_E0 * j0(k * r)).ravel(),
                Bphi=(-PILL_E0 / C_LIGHT * j1(k * r)).ravel())


def write_map(path, kind, data, **attrs):
    with h5py.File(path, "w") as h:
        h.attrs["type"] = kind
        for key, value in attrs.items():
            h.attrs[key] = value
        for name, values in data.items():
            h.create_dataset(name, data=values).attrs["units"] = "m" if name in ("x", "y", "z", "r") else "T"
    return str(path)


def beam(x, y, z, ux, uy, uz):
    arrays = np.broadcast_arrays(*(np.atleast_1d(v) for v in (x, y, z, ux, uy, uz)))
    tensors = [torch.tensor(np.array(v, dtype=float)) for v in arrays]
    x, y, z, ux, uy, uz = tensors
    return dict(x=x, y=y, z=z, ux=ux, uy=uy, uz=uz, q=torch.full_like(x, -1e-15), emission_time_s=torch.zeros_like(x))


def run(machine, particles, n_steps, params=None):
    return machine.track_differentiable(params=params, beam=particles, n_steps=n_steps, device="cpu",
                                        space_charge=False, return_particles=True)


def machine(tmp_path, **elements):
    return Injector("", 1.0, absolute_phases=True, dt_s=1e-12, base_dir=tmp_path,
                    space_charge=SpaceChargeSettings(enabled=False), **elements)


def random_points(n, r_max, z0, z1, seed=1):
    rng = np.random.default_rng(seed)
    r, phi = r_max * np.sqrt(rng.random(n)), 2.0 * math.pi * rng.random(n)
    return r * np.cos(phi), r * np.sin(phi), z0 + (z1 - z0) * rng.random(n)


def relative_error(got, exact, scale):
    return max(float(np.abs(g.numpy() - e).max()) for g, e in zip(got, exact)) / scale


def test_2d_solenoid_map_matches_the_current_loop_and_converges():
    x, y, z = random_points(500, 0.019, -0.19, 0.19)
    r = np.hypot(x, y)
    br, bz, _ = loop_field(r, z)
    exact = (br * x / r, br * y / r, bz)
    points = [torch.from_numpy(v) for v in (x, y, z)]

    def error(step):
        data = loop_points(dr=step, dz=2 * step)
        m = FieldMap2D(data["r"], data["z"], Br=data["Br"], Bz=data["Bz"], b_max_T=LOOP_B0, device="cpu")
        return relative_error(m(*points)[3:], exact, LOOP_B0)

    coarse, fine = error(2e-3), error(1e-3)
    assert fine < 1e-3  # bilinear error h^2 B'' / 8 for dz = 2 mm on a 5 cm loop
    assert coarse / fine > 3.0  # second order in the spacing


def test_tracking_a_2d_solenoid_map_conserves_canonical_angular_momentum(tmp_path):
    path = write_map(tmp_path / "loop.hdf5", "2DMagnetoStatic", loop_points(dr=5e-4, dz=1e-3))
    m = machine(tmp_path, solenoids=[Solenoid(path, z_m=0.2, b_max_T=LOOP_B0)])  # loop centre at z = 0.2
    uz = 10.0 * C_LIGHT
    start = beam([8e-3, -4e-3, 1e-3], [2e-3, 9e-3, -1e-3], 0.05, [0.0, 0.01 * C_LIGHT, 0.0], 0.0, uz)
    end = run(m, start, n_steps=1000)

    def invariant(p):
        r = torch.hypot(p["x"], p["y"]).numpy()
        a = loop_field(r, p["z"].numpy() - 0.2)[2]  # exact vector potential, not the map
        return (p["x"] * p["uy"] - p["y"] * p["ux"]).numpy() + QM * r * a, QM * r * a

    before, _ = invariant(start)
    after, potential_term = invariant(end)
    assert float(end["z"].min()) > 0.3  # went right through the lens
    assert np.abs(potential_term).max() > 0.0
    assert np.abs(after - before).max() < 2e-3 * np.abs(QM * 0.008**2 * LOOP_B0 / 2)
    assert float(torch.hypot(end["ux"], end["uy"]).max()) > 0.02 * C_LIGHT  # and was rotated and focused by it


def test_2d_pillbox_map_matches_exact_fields_and_equations_of_motion(tmp_path):
    path = write_map(tmp_path / "pill.hdf5", "2DElectroDynamic", pillbox_points(), cavity_type="StandingWave")
    frequency, phase_deg = PILL_OMEGA / (2 * math.pi), 200.0
    k = PILL_OMEGA / C_LIGHT

    def exact(x, y, t):
        r = np.hypot(x, y)
        angle = PILL_OMEGA * t + math.radians(phase_deg - 90.0)  # absolute ASTRA phase, as Injector applies it
        ez = PILL_E0 * j0(k * r) * math.cos(angle)
        bphi = -PILL_E0 / C_LIGHT * j1(k * r) * math.sin(angle)
        return np.array([0 * ez, 0 * ez, ez]), np.array([-bphi * y / r, bphi * x / r, 0 * ez])

    x, y, z = random_points(300, 0.019, 1e-3, PILL_L - 1e-3)
    t = 3.7e-11
    field = field_map_from_hdf5(path, e_max_V_per_m=PILL_E0, frequency_hz=frequency,
                                phase_rad=math.radians(phase_deg - 90.0), device="cpu")
    got = field(*[torch.from_numpy(v) for v in (x, y, z)], t)
    e, b = exact(x, y, t)
    assert relative_error(got[:3], e, PILL_E0) < 2e-4
    assert relative_error(got[3:], b, PILL_E0 / C_LIGHT) < 2e-4

    state0 = [6e-3, -3e-3, 2e-3, 0.05 * C_LIGHT, 0.02 * C_LIGHT, 2.0 * C_LIGHT]
    n_steps, dt = 4800, 2.5e-14  # the push is first order in dt

    def rhs(t, s):
        u = s[3:]
        v = u / math.sqrt(1.0 + u @ u / C_LIGHT**2)
        e, b = exact(s[0], s[1], t)
        return np.concatenate([v, QM * (e + np.cross(v, b))])

    reference = solve_ivp(rhs, (0.0, n_steps * dt), state0, rtol=1e-11, atol=1e-12).y[:, -1]
    m = Injector("", 1.0, absolute_phases=True, dt_s=dt, base_dir=tmp_path,
                 space_charge=SpaceChargeSettings(enabled=False),
                 cavities=[Cavity(path, 0.0, PILL_E0, frequency, phase_deg=phase_deg, crest_deg=-90.0)])
    end = run(m, beam(*state0), n_steps)
    got = np.array([float(end[c][0]) for c in ("x", "y", "z", "ux", "uy", "uz")])
    assert reference[2] < PILL_L - 1e-3  # the whole path is inside the cavity
    np.testing.assert_allclose(got[:3], reference[:3], atol=2e-6)
    np.testing.assert_allclose(got[3:], reference[3:], atol=2e-4 * C_LIGHT)


def test_3d_map_reproduces_linear_fields_with_points_in_any_order():
    x, y, z = (a.ravel() for a in np.meshgrid(np.linspace(-0.02, 0.02, 5), np.linspace(-0.01, 0.01, 7),
                                              np.linspace(0.0, 0.1, 9), indexing="ij"))
    components = dict(Bx=2.0 * x + 3.0 * y + 5.0 * z, By=7.0 * x - 2.0 * y, Bz=1.0 + 11.0 * z)
    order = np.random.default_rng(0).permutation(x.size)
    m = FieldMap3D(x[order], y[order], z[order], **{k: v[order] for k, v in components.items()},
                   b_max_T=2.0 * (1.0 + 11.0 * 0.1), device="cpu")  # on-axis peak of Bz is 2.1, so scale = 2
    px, py, pz = (torch.tensor(v, dtype=torch.float64) for v in ([0.013, -0.02, 0.03], [-0.004, 0.01, 0.0],
                                                                  [0.033, 0.1, 0.05]))
    got = m(px, py, pz)
    want = (2 * px + 3 * py + 5 * pz, 7 * px - 2 * py, 1 + 11 * pz)
    for g, w in zip(got[3:], want):
        torch.testing.assert_close(g[:2], 2.0 * w[:2], atol=1e-12, rtol=1e-12)
        assert float(g[2]) == 0.0  # outside the grid in x
    assert all(float(c.abs().max()) == 0.0 for c in got[:3])


def test_3d_pillbox_and_loop_maps_match_exact_fields():
    axis, z_axis = np.linspace(-0.016, 0.016, 33), np.linspace(0.0, PILL_L, 51)
    x, y, z = (a.ravel() for a in np.meshgrid(axis, axis, z_axis, indexing="ij"))
    r = np.hypot(x, y)
    safe = np.where(r > 0, r, 1.0)
    k = PILL_OMEGA / C_LIGHT
    ez, bphi = PILL_E0 * j0(k * r), -PILL_E0 / C_LIGHT * j1(k * r)
    cavity = dict(Ez=ez, Bx=-bphi * y / safe, By=bphi * x / safe)
    m = FieldMap3D(x, y, z, **cavity, e_max_V_per_m=PILL_E0, frequency_hz=PILL_OMEGA / (2 * math.pi), device="cpu")
    px, py, pz = random_points(300, 0.015, 1e-3, PILL_L - 1e-3)
    pr = np.hypot(px, py)
    t = 3.7e-11
    got = m(*[torch.from_numpy(v) for v in (px, py, pz)], t)
    angle = PILL_OMEGA * t
    bphi_t = -PILL_E0 / C_LIGHT * j1(k * pr) * math.sin(angle)
    assert relative_error(got[2:3], (PILL_E0 * j0(k * pr) * math.cos(angle),), PILL_E0) < 5e-4
    assert relative_error(got[3:5], (-bphi_t * py / pr, bphi_t * px / pr), PILL_E0 / C_LIGHT) < 5e-4

    br, bz, _ = loop_field(r, z - 0.025)
    m = FieldMap3D(x, y, z, Bx=br * x / safe, By=br * y / safe, Bz=bz, b_max_T=LOOP_B0, device="cpu")
    br, bz, _ = loop_field(pr, pz - 0.025)
    got = m(*[torch.from_numpy(v) for v in (px, py, pz)])
    assert relative_error(got[3:], (br * px / pr, br * py / pr, bz), LOOP_B0) < 5e-4


@pytest.mark.parametrize("change", [lambda b: -b, lambda b: b * 4e-7 * math.pi, lambda b: 0 * b])
def test_rf_map_with_b_in_the_wrong_sign_unit_or_missing_is_refused(change):
    data = pillbox_points()
    data["Bphi"] = change(data["Bphi"])
    with pytest.raises(ValueError, match="does not match E"):
        FieldMap2D(data.pop("r"), data.pop("z"), **data, e_max_V_per_m=PILL_E0, frequency_hz=PILL_OMEGA / (2 * math.pi),
                   device="cpu")


def test_bad_maps_are_refused(tmp_path):
    data = loop_points()
    with pytest.raises(ValueError, match="fill"):
        FieldMap2D(data["r"][1:], data["z"][1:], Br=data["Br"][1:], Bz=data["Bz"][1:], b_max_T=0.1, device="cpu")
    with pytest.raises(ValueError, match="uniform"):
        FieldMap2D(data["r"] ** 2, data["z"], Br=data["Br"], Bz=data["Bz"], b_max_T=0.1, device="cpu")
    with pytest.raises(ValueError, match="r = 0"):
        FieldMap2D(data["r"] + 1e-3, data["z"], Br=data["Br"], Bz=data["Bz"], b_max_T=0.1, device="cpu")
    with pytest.raises(ValueError, match="b_max_T"):
        FieldMap2D(data["r"], data["z"], Br=data["Br"], Bz=data["Bz"], device="cpu")
    path = write_map(tmp_path / "missing.hdf5", "2DMagnetoStatic", {k: data[k] for k in ("r", "z", "Bz")})
    with pytest.raises(ValueError, match="Br"):
        field_map_from_hdf5(path, b_max_T=0.1)
    path = write_map(tmp_path / "static_e.hdf5", "2DElectroStatic", data)
    with pytest.raises(NotImplementedError, match="2DElectroStatic"):
        field_map_from_hdf5(path, e_max_V_per_m=1.0)


def test_a_map_with_only_noise_on_the_axis_is_not_scaled_up():
    x, y, z = (a.ravel() for a in np.meshgrid(*(np.linspace(-0.01, 0.01, 5),) * 2, np.linspace(0, 0.1, 5), indexing="ij"))
    with pytest.raises(ValueError, match="on the axis"):  # a quadrupole with 1e-9 T of solver noise in Bz
        FieldMap3D(x, y, z, Bx=0.5 * y, By=0.5 * x, Bz=np.full(x.size, 1e-9), b_max_T=0.2, device="cpu")


def test_float32_coordinates_still_have_an_axis():
    axis = np.linspace(-0.016, 0.016, 33, dtype=np.float32)
    axis[16] = 2e-9  # what start + i * step can leave at the centre in float32
    x, y, z = (a.ravel() for a in np.meshgrid(axis, axis, np.linspace(0, 0.1, 5), indexing="ij"))
    FieldMap3D(x, y, z, Bz=np.ones(x.size), b_max_T=0.2, device="cpu")


def test_every_field_in_a_file_is_tracked_or_refused(tmp_path):
    data = pillbox_points()
    data["Bz"] = np.full(data["r"].size, 0.01)
    path = write_map(tmp_path / "extra.hdf5", "2DElectroDynamic", data, cavity_type="StandingWave")
    m = field_map_from_hdf5(path, e_max_V_per_m=PILL_E0, frequency_hz=PILL_OMEGA / (2 * math.pi), device="cpu")
    zero = torch.zeros(1, dtype=torch.float64)
    quarter = 0.5 * math.pi / PILL_OMEGA
    assert float(m(zero, zero, zero + 0.02, quarter)[5]) == pytest.approx(0.01)
    data = loop_points() | {"Ez": np.ones(loop_points()["r"].size)}
    path = write_map(tmp_path / "static_with_e.hdf5", "2DMagnetoStatic", data)
    with pytest.raises(NotImplementedError, match="static"):
        field_map_from_hdf5(path, b_max_T=0.1, device="cpu")


def _one_d_solenoid(tmp_path):
    z = np.arange(-0.2, 0.2 + 5e-4, 1e-3)
    np.savetxt(tmp_path / "axis.dat", np.column_stack([z, loop_field(0.0, z)[1]]))
    return "axis.dat"


@pytest.mark.parametrize("placement", [{}, dict(x_m=3e-3, y_m=-2e-3), dict(xrot_rad=4e-3, yrot_rad=-3e-3)])
def test_2d_solenoid_agrees_with_its_on_axis_profile_near_the_axis(tmp_path, placement):
    """The paraxial 1D solenoid is the independent near-axis reference, placed and unplaced."""
    path = write_map(tmp_path / "loop.hdf5", "2DMagnetoStatic", loop_points(dr=5e-4, dz=1e-3))
    start = beam([3e-4, -2e-4], [1e-4, 3e-4], 0.02, 0.0, 0.0, 10.0 * C_LIGHT)
    two = run(machine(tmp_path, solenoids=[Solenoid(path, 0.2, LOOP_B0, **placement)]), start, 1000)
    one = run(machine(tmp_path, solenoids=[Solenoid(_one_d_solenoid(tmp_path), 0.2, LOOP_B0, **placement)]), start, 1000)
    off = run(machine(tmp_path, solenoids=[Solenoid(path, 0.2, LOOP_B0)]), start, 1000)
    kick = float(torch.hypot(off["ux"], off["uy"]).max())
    placed_kick = max(float((two[c] - off[c]).abs().max()) for c in ("ux", "uy"))
    for c in ("ux", "uy"):
        assert float((two[c] - one[c]).abs().max()) < 1e-3 * max(kick, placed_kick)
    if placement:
        assert placed_kick > 0.05 * kick  # the placement did something, and both maps agree on it


def test_track_records_statistics_and_map_survives_yaml(tmp_path):
    write_map(tmp_path / "loop.hdf5", "2DMagnetoStatic", loop_points(dr=5e-4, dz=1e-3))
    rng = np.random.default_rng(2)
    rows = np.zeros((64, 10))  # x y z px py pz clock charge index status; row 0 is the reference particle
    rows[:, :2] = rng.normal(0.0, 3e-4, (64, 2))
    rows[1:, 3:5] = rng.normal(0.0, 3e3, (63, 2))  # eV/c, a real emittance (a cold beam's is rounding noise)
    rows[0, 5], rows[:, 7], rows[:, 8], rows[:, 9] = 5e6, -1e-6, 1, 5
    np.savetxt(tmp_path / "beam.astra", rows)

    def tracked(file):
        m = Injector("beam.astra", 0.35, absolute_phases=True, dt_s=2e-12, base_dir=tmp_path,
                     space_charge=SpaceChargeSettings(enabled=False), solenoids=[Solenoid(file, 0.2, LOOP_B0)])
        m.save(tmp_path / "machine.yaml")
        return Injector.load(tmp_path / "machine.yaml").track(device="cpu", use_compile=False, verbose=False,
                                                              record_every=5)

    two, one = tracked("loop.hdf5"), tracked(_one_d_solenoid(tmp_path))
    for key in ("sigma_x_mm", "emit_can_x_mm_mrad"):
        a, b = np.asarray(two["trajectory"][key]), np.asarray(one["trajectory"][key])
        np.testing.assert_allclose(a, b, rtol=2e-3, atol=1e-6)


def test_cavity_map_autophases_like_its_on_axis_profile(tmp_path):
    path = write_map(tmp_path / "pill.hdf5", "2DElectroDynamic", pillbox_points(), cavity_type="StandingWave")
    z = np.arange(0, PILL_L + 5e-4, 1e-3)
    np.savetxt(tmp_path / "axis.dat", np.column_stack([z, np.ones_like(z)]))
    rows = np.zeros((2, 10))
    rows[:, 7], rows[:, 8], rows[:, 9] = -1e-6, 1, -1
    np.savetxt(tmp_path / "beam.astra", rows)

    def crest(file):
        m = Injector("beam.astra", PILL_L, base_dir=tmp_path,
                     cavities=[Cavity(file, 0.0, PILL_E0, PILL_OMEGA / (2 * math.pi))])
        gains = m.auto_phase(verbose=False)
        return m.cavities[0].crest_deg, gains[0]

    assert crest(path) == pytest.approx(crest("axis.dat"), rel=1e-6)
    shutil.copy(path, tmp_path / "TWS_pill.h5")  # neither the name nor the .h5 suffix changes what the file is
    assert crest("TWS_pill.h5") == pytest.approx(crest(path), rel=1e-12)


@pytest.mark.parametrize("knob, step", [("solenoids[0].b_max_T", 1e-5), ("cavities[0].phase_deg", 1e-3),
                                        ("cavities[0].e_max_V_per_m", 1e3)])
def test_map_gradients_match_finite_differences(tmp_path, knob, step):
    sol = write_map(tmp_path / "loop.hdf5", "2DMagnetoStatic", loop_points())
    cav = write_map(tmp_path / "pill.hdf5", "2DElectroDynamic", pillbox_points(), cavity_type="StandingWave")
    m = machine(tmp_path, solenoids=[Solenoid(sol, 0.05, 0.2)],
                cavities=[Cavity(cav, 0.0, PILL_E0, PILL_OMEGA / (2 * math.pi), phase_deg=200.0, crest_deg=-90.0)])
    start = beam([0.0, 2e-3], [0.0, -1e-3], 2e-3, 0.0, 0.0, 2.0 * C_LIGHT)  # one particle exactly on the axis
    value = {"solenoids[0].b_max_T": 0.2, "cavities[0].phase_deg": 200.0,
             "cavities[0].e_max_V_per_m": PILL_E0}[knob]

    def out(v):
        p = run(m, start, 150, params={knob: v})
        return p["ux"].sum() + p["uy"].sum() + p["uz"].sum()

    leaf = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    out(leaf).backward()
    numeric = (out(value + step) - out(value - step)) / (2 * step)
    assert torch.isfinite(leaf.grad)
    assert float(leaf.grad) == pytest.approx(float(numeric), rel=1e-5)


# --- 3D RF maps: graded grids, an axis between nodes, complex amplitudes, deflecting fields ---------------------------------

PW_E0, PW_K = 30e6, 2.0 * math.pi / 0.1  # a plane wave along z, E along x: a transverse field on the axis, none along z
PW_OMEGA = PW_K * C_LIGHT


def plane_wave_points(x_nodes, y_nodes, z_nodes, sign=1.0):
    """``E_c = x E0 exp(-i k z)`` and ``B_c = y (E0 / c) exp(-i k z)``, a travelling wave (the phasor is truly complex)."""
    x, y, z = (a.ravel() for a in np.meshgrid(x_nodes, y_nodes, z_nodes, indexing="ij"))
    wave = np.exp(-1j * PW_K * z)
    zero = np.zeros(x.size)
    return dict(x=x, y=y, z=z, ExRe=PW_E0 * wave.real, ExIm=PW_E0 * wave.imag, EyRe=zero, EyIm=zero, EzRe=zero, EzIm=zero,
                BxRe=zero, BxIm=zero, ByRe=sign * PW_E0 / C_LIGHT * wave.real, ByIm=sign * PW_E0 / C_LIGHT * wave.imag,
                BzRe=zero, BzIm=zero)


PW_Z = np.arange(0.0, 0.5 + 1e-9, 5e-4)


def test_3d_map_with_no_node_on_the_axis_matches_the_pillbox():
    half = np.arange(0.25e-3, 0.016, 0.5e-3)  # x and y nodes at +-0.25 mm, +-0.75 mm ...: none on the axis
    axis, z_axis = np.concatenate([-half[::-1], half]), np.arange(0.0, PILL_L + 1e-9, 5e-4)
    x, y, z = (a.ravel() for a in np.meshgrid(axis, axis, z_axis, indexing="ij"))
    r = np.hypot(x, y)
    k = PILL_OMEGA / C_LIGHT
    bphi = -PILL_E0 / C_LIGHT * j1(k * r)
    m = FieldMap3D(x, y, z, Ez=PILL_E0 * j0(k * r), Bx=-bphi * y / r, By=bphi * x / r, e_max_V_per_m=PILL_E0,
                   frequency_hz=PILL_OMEGA / (2 * math.pi), device="cpu")
    px, py, pz = random_points(300, 0.015, 1e-3, PILL_L - 1e-3)
    pr, t = np.hypot(px, py), 3.7e-11
    got = m(*[torch.from_numpy(v) for v in (px, py, pz)], t)
    angle = PILL_OMEGA * t
    bphi_t = -PILL_E0 / C_LIGHT * j1(k * pr) * math.sin(angle)
    assert relative_error(got[2:3], (PILL_E0 * j0(k * pr) * math.cos(angle),), PILL_E0) < 5e-4
    assert relative_error(got[3:5], (-bphi_t * py / pr, bphi_t * px / pr), PILL_E0 / C_LIGHT) < 5e-4
    assert float(m(*[torch.tensor([v]) for v in (0.0, 0.0, 0.02)], t)[2]) == pytest.approx(PILL_E0 * math.cos(angle), rel=5e-4)
    outside = m(torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0]), torch.tensor([-1e-3, PILL_L + 1e-3]), t)
    assert all(float(c.abs().max()) == 0.0 for c in outside)  # and the field stops at the ends of the grid


def test_a_complex_map_is_a_phase_rotation_of_a_real_one():
    axis, z_axis = np.linspace(-0.016, 0.016, 33), np.linspace(0.0, PILL_L, 51)
    x, y, z = (a.ravel() for a in np.meshgrid(axis, axis, z_axis, indexing="ij"))
    r = np.hypot(x, y)
    safe = np.where(r > 0, r, 1.0)
    k = PILL_OMEGA / C_LIGHT
    ez, bphi = PILL_E0 * j0(k * r), -PILL_E0 / C_LIGHT * j1(k * r)
    frequency, psi = PILL_OMEGA / (2 * math.pi), 0.7
    real = FieldMap3D(x, y, z, Ez=ez, Bx=-bphi * y / safe, By=bphi * x / safe, e_max_V_per_m=PILL_E0, frequency_hz=frequency,
                      phase_rad=0.3, device="cpu")
    # B = B_map sin(angle) = Re[-i B_map exp(i angle)], and a common factor exp(i psi) is undone by phase - psi
    turn = np.exp(1j * psi)
    cplx = FieldMap3D(x, y, z, Ez=ez * turn, Bx=-1j * -bphi * y / safe * turn, By=-1j * bphi * x / safe * turn,
                      e_max_V_per_m=PILL_E0, frequency_hz=frequency, phase_rad=0.3 - psi, device="cpu")
    assert cplx.phasor and not real.phasor and cplx.scale == pytest.approx(real.scale, rel=1e-12)
    px, py, pz = random_points(200, 0.015, 1e-3, PILL_L - 1e-3)
    for t in (0.0, 3.7e-11, 9e-11):
        a, b = (m(*[torch.from_numpy(v) for v in (px, py, pz)], t) for m in (real, cplx))
        for ca, cb in zip(a, b):
            torch.testing.assert_close(ca, cb, atol=1e-9 * PILL_E0, rtol=0.0)


def test_a_complex_gun_map_autophases_to_the_crest_of_its_real_twin_rotated_by_its_phase(tmp_path):
    axis, z_axis = np.linspace(-0.016, 0.016, 33), np.linspace(0.0, PILL_L, 51)
    x, y, z = (a.ravel() for a in np.meshgrid(axis, axis, z_axis, indexing="ij"))
    r = np.hypot(x, y)
    safe, k, zero = np.where(r > 0, r, 1.0), PILL_OMEGA / C_LIGHT, np.zeros_like(x)
    b = PILL_E0 / C_LIGHT * j1(k * r)
    real = dict(Ex=zero, Ey=zero, Ez=PILL_E0 * j0(k * r), Bx=b * y / safe, By=-b * x / safe, Bz=zero)
    psi = 0.7  # E and B both turned by exp(i psi): the field at phase phi is the real map's at phi + psi
    cplx = {f"{c}{part}": f(v * np.exp(1j * psi) * (-1j if c[0] == "B" else 1.0))
            for c, v in real.items() for part, f in (("Re", np.real), ("Im", np.imag))}
    rows = np.zeros((2, 10))
    rows[:, 7], rows[:, 8], rows[:, 9] = -1e-6, 1, -1
    np.savetxt(tmp_path / "beam.astra", rows)

    def crest(name, data):
        path = write_map(tmp_path / f"{name}.hdf5", "3DElectroDynamic", dict(x=x, y=y, z=z, **data))
        m = Injector("beam.astra", PILL_L, base_dir=tmp_path,
                     cavities=[Cavity(path, 0.0, PILL_E0, PILL_OMEGA / (2 * math.pi))])
        gains = m.auto_phase(verbose=False)
        return m.cavities[0].crest_deg, gains[0]

    (crest_real, gain_real), (crest_cplx, gain_cplx) = crest("real", real), crest("cplx", cplx)
    assert gain_real > 0.05 and gain_cplx == pytest.approx(gain_real, rel=1e-3)  # read off the 0.2 degree grid
    assert abs((crest_cplx - crest_real + math.degrees(psi) + 180.0) % 360.0 - 180.0) < 0.3  # the scan's 0.2 degree grid


@pytest.mark.parametrize("x_nodes", [[-0.01, 0.0, 0.01], [-0.015, -0.005, 0.005, 0.015]])
def test_travelling_plane_wave_map_follows_the_exact_equations_of_motion(tmp_path, x_nodes):
    path = write_map(tmp_path / "wave.hdf5", "3DElectroDynamic", plane_wave_points(x_nodes, x_nodes, PW_Z))
    frequency, phase_deg = PW_OMEGA / (2 * math.pi), 200.0
    state0 = [2e-3, -1e-3, 1e-3, 0.1 * C_LIGHT, 0.0, 2.0 * C_LIGHT]
    n_steps, dt = 4800, 2.5e-14

    def fields(t, s):
        wave = PW_E0 * math.cos(PW_OMEGA * t - PW_K * s[2] + math.radians(phase_deg - 90.0))
        return np.array([wave, 0.0, 0.0]), np.array([0.0, wave / C_LIGHT, 0.0])

    def rhs(t, s):
        v = s[3:] / math.sqrt(1.0 + s[3:] @ s[3:] / C_LIGHT**2)
        e, b = fields(t, s)
        return np.concatenate([v, QM * (e + np.cross(v, b))])

    reference = solve_ivp(rhs, (0.0, n_steps * dt), state0, rtol=1e-11, atol=1e-12).y[:, -1]

    m = Injector("", 1.0, absolute_phases=True, dt_s=dt, base_dir=tmp_path, space_charge=SpaceChargeSettings(enabled=False),
                 cavities=[Cavity(path, 0.0, PW_E0, frequency, phase_deg=phase_deg, crest_deg=-90.0)])
    end = run(m, beam(*state0), n_steps)
    got = np.array([float(end[c][0]) for c in ("x", "y", "z", "ux", "uy", "uz")])
    assert reference[2] < 0.04 and abs(reference[3] - state0[3]) > 0.05 * C_LIGHT  # a long path, and the wave deflected it
    # What is left is mostly the linear interpolation in z (0.5 mm nodes, so up to (k dz)^2 / 8 = 1e-4 of the field, a bound
    # of 6e4 m/s on the momentum, the signs of the error mostly cancelling: 6.7e3 measured, 2e3 with 0.25 mm nodes); the
    # first-order push contributes 1.6e3 m/s at this dt and halves with it
    np.testing.assert_allclose(got[:3], reference[:3], atol=5e-7)
    np.testing.assert_allclose(got[3:], reference[3:], atol=3e4)


def test_a_deflecting_map_is_scaled_by_its_transverse_field_and_has_no_crest(tmp_path):
    nodes = [-0.01, 0.0, 0.01]
    path = write_map(tmp_path / "wave.hdf5", "3DElectroDynamic", plane_wave_points(nodes, nodes, PW_Z))
    m = field_map_from_hdf5(path, e_max_V_per_m=0.5 * PW_E0, frequency_hz=PW_OMEGA / (2 * math.pi), device="cpu")
    assert m.component == "Ex" and m.scale == pytest.approx(0.5)
    out = m(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.1]), 0.0)  # 0.1 m is one wavelength: exp(-ikz) = 1
    assert float(out[0]) == pytest.approx(0.5 * PW_E0) and float(out[4]) == pytest.approx(0.5 * PW_E0 / C_LIGHT)
    rows = np.zeros((2, 10))
    rows[:, 7], rows[:, 8], rows[:, 9] = -1e-6, 1, -1
    np.savetxt(tmp_path / "beam.astra", rows)
    machine_ = Injector("beam.astra", 0.3, base_dir=tmp_path,
                        cavities=[Cavity(path, 0.0, PW_E0, PW_OMEGA / (2 * math.pi), phase_deg=15.0)])
    assert machine_.auto_phase(verbose=False) == [0.0]
    assert machine_.cavities[0].crest_deg == 0.0


@pytest.mark.parametrize("change, message", [(lambda p: {**p, "ByRe": -p["ByRe"], "ByIm": -p["ByIm"]}, "does not match E"),
                                             (lambda p: {k: 1.5 * v if k[0] == "B" else v for k, v in p.items()}, "does not match E"),
                                             (lambda p: {k: v for k, v in p.items() if k != "BzIm"}, "BzIm")])
def test_complex_maps_with_b_of_the_wrong_sign_size_or_missing_are_refused(tmp_path, change, message):
    nodes = [-0.01, 0.0, 0.01]
    path = write_map(tmp_path / "wave.hdf5", "3DElectroDynamic", change(plane_wave_points(nodes, nodes, PW_Z)))
    with pytest.raises(ValueError, match=message):
        field_map_from_hdf5(path, e_max_V_per_m=PW_E0, frequency_hz=PW_OMEGA / (2 * math.pi), device="cpu")


@pytest.mark.parametrize("knob, step", [("cavities[0].phase_deg", 1e-3), ("cavities[0].e_max_V_per_m", 1e3)])
def test_complex_map_gradients_match_finite_differences(tmp_path, knob, step):
    nodes = [-0.01, 0.0, 0.01]
    path = write_map(tmp_path / "wave.hdf5", "3DElectroDynamic", plane_wave_points(nodes, nodes, PW_Z))
    m = machine(tmp_path, cavities=[Cavity(path, 0.0, PW_E0, PW_OMEGA / (2 * math.pi), phase_deg=200.0, crest_deg=-90.0)])
    start = beam([0.0, 2e-3], [0.0, -1e-3], 2e-3, 0.0, 0.0, 2.0 * C_LIGHT)
    value = {"cavities[0].phase_deg": 200.0, "cavities[0].e_max_V_per_m": PW_E0}[knob]

    def out(v):
        p = run(m, start, 150, params={knob: v})
        return p["ux"].sum() + p["uy"].sum() + p["uz"].sum()

    leaf = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    out(leaf).backward()
    numeric = (out(value + step) - out(value - step)) / (2 * step)
    assert torch.isfinite(leaf.grad)
    assert float(leaf.grad) == pytest.approx(float(numeric), rel=1e-5)
