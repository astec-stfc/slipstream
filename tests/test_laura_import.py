"""Direct LAURA import against LAURA's own elegant export of the same live lattice (optional installed CLARA data)."""
import math
import warnings

import pytest
import torch

from slipstream.tracking.native.laura_import import parse_laura_lattice
from slipstream.tracking.native.lattice_import import parse_elegant_lattice
from slipstream.tracking.native.linac import LinacTracker

LAURA = pytest.importorskip("laura.laura").LAURA
CLARA = pytest.importorskip("laura_lattices.CLARA")

COMMON = ("kind", "length", "angle", "k1", "k2", "e1", "e2", "cell_length",
          "csr", "csr_drift_rho_m", "csr_drift_start_m", "csr_drift_phi_m")
BEND = ("hgap", "fint", "edge_order")
CSR = ("csr_bins", "csr_sg_halfwidth", "csr_n_slices")


def reparsed(lattice, section, directory):
    from laura.translator.converters.section import SectionLatticeTranslator

    path = directory / f"{section}.lte"
    path.write_text(SectionLatticeTranslator.from_section(lattice.sections[section]).to_elegant())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parse_elegant_lattice(path, section)


def live_machine():
    """CLARA with a gradient and a roll set on a bend and a quad, and CSR off on one bend."""
    lattice = LAURA(lattice=CLARA)
    bend = lattice["CLA-FEA-MAG-DIP-01"]
    bend.magnetic.multipoles.K1L.normal = 0.1
    bend.magnetic.tilt = 0.02
    lattice["CLA-FEA-MAG-DIP-02"].simulation.csr_enable = False
    lattice["CLA-FEA-MAG-QUAD-01"].magnetic.tilt = 0.03
    return lattice


@pytest.mark.parametrize("section", ["FEA", "L01", "L4H"])
def test_direct_import_matches_exported_elegant_text(section, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the export writes converted wake files
    lattice = live_machine()
    direct = parse_laura_lattice(lattice, section, load_wakes=False)
    text = reparsed(lattice, section, tmp_path)
    assert [e.name for e in direct if e.kind != "drift"] == [e.name for e in text if e.kind != "drift"]
    assert len(direct) == len(text)
    for a, b in zip(direct, text):
        names = COMMON + (BEND if a.kind == "bend" else ()) + (CSR if a.csr else ())
        for name in names:
            expected = getattr(b, name)
            if isinstance(expected, float):
                expected = pytest.approx(expected, rel=1e-9, abs=1e-12)
            assert getattr(a, name) == expected, (a.name, name)
    if section == "FEA":  # the elegant importer drops bend and quad TILT, so check it against the live values
        tilts = {e.name: e.tilt for e in direct if e.tilt}
        assert tilts == {"CLA-FEA-MAG-DIP-01": pytest.approx(0.02), "CLA-FEA-MAG-QUAD-01": pytest.approx(0.03)}


@pytest.mark.parametrize("section, cells", [("L01", 61.0), ("L4H", 90.0)])
def test_wake_is_applied_per_cell(section, cells):
    cavity, = [e for e in parse_laura_lattice(CLARA, section) if e.wake is not None]
    assert cavity.length / cavity.cell_length == pytest.approx(cells, rel=1e-4)


def test_wake_switched_off_in_laura_is_not_loaded():
    lattice = LAURA(lattice=CLARA)
    lattice["CLA-L01-LIN-CAV-01"].simulation.wakefield_enable = False
    assert all(e.wake is None and e.transverse_wake_x is None for e in parse_laura_lattice(lattice, "L01"))


def test_csr_selected_bend_keeps_its_bins():
    lattice = LAURA(lattice=CLARA)
    bend = lattice["CLA-FEA-MAG-DIP-01"]
    bend.simulation.csr_enable = False
    bend.simulation.csr_bins = 64
    specs = parse_laura_lattice(lattice, "FEA", csr_bends=[bend.name])
    assert [e.csr_bins for e in specs if e.csr] == [64]


def test_quad_roll_error_is_imported_as_tilt():
    lattice = LAURA(lattice=CLARA)
    lattice["CLA-FEA-MAG-QUAD-01"].physical.error.rotation.psi = 0.01
    specs = parse_laura_lattice(lattice, "FEA")
    assert [e.tilt for e in specs if e.name == "CLA-FEA-MAG-QUAD-01"] == [pytest.approx(0.01)]


def test_csr_bend_selection():
    lattice = LAURA(lattice=CLARA)
    default = [e for e in parse_laura_lattice(lattice, "FEA") if e.kind == "bend"]
    assert default and all(e.csr for e in default)

    chosen = default[-1].name
    specs = parse_laura_lattice(lattice, "FEA", csr_bends=[chosen.lower()])
    assert [e.name for e in specs if e.csr] == [chosen]
    first = next(i for i, e in enumerate(specs) if e.csr)
    assert all(e.csr_drift_rho_m is None for e in specs[:first])
    assert specs[first + 1].csr_drift_rho_m == pytest.approx(specs[first].length / specs[first].angle)

    assert not any(e.csr or e.csr_drift_rho_m is not None for e in parse_laura_lattice(lattice, "FEA", csr_bends=()))
    with pytest.raises(ValueError, match="CLA-FEA-MAG-QUAD-01"):
        parse_laura_lattice(lattice, "FEA", csr_bends=["CLA-FEA-MAG-QUAD-01"])


def test_imported_bends_apply_csr():
    specs = parse_laura_lattice(CLARA, "FEA")
    generator = torch.Generator().manual_seed(1)
    particles = torch.randn(500, 6, dtype=torch.float64, generator=generator) * 1e-4
    kwargs = dict(energy_eV=250e6, bunch_charge_C=250e-12, fast_collective_effects=True)
    on, _ = LinacTracker(specs, csr=True, **kwargs).track(particles)
    off, _ = LinacTracker(specs, csr=False, **kwargs).track(particles)
    assert torch.isfinite(on).all()
    assert (on[..., 5] - off[..., 5]).abs().max() > 1e-6


def test_powered_deflector_is_refused():
    lattice = LAURA(lattice=CLARA)
    off = parse_laura_lattice(lattice, "S07")
    assert [e.kind for e in off if e.name == "CLA-S07-DIA-TDC-01"] == ["drift"]
    lattice["CLA-S07-DIA-TDC-01"].simulation.field_amplitude = 5e6
    with pytest.raises(NotImplementedError, match="TDC"):
        parse_laura_lattice(lattice, "S07")


@pytest.mark.parametrize("group, axis", [("position", "x"), ("rotation", "theta"), ("rotation", "phi"), ("rotation", "psi")])
def test_misaligned_bend_warns(group, axis):
    lattice = LAURA(lattice=CLARA)
    setattr(getattr(lattice["CLA-FEA-MAG-DIP-01"].physical.error, group), axis, 1e-4)
    with pytest.warns(UserWarning, match="CLA-FEA-MAG-DIP-01: magnet misalignments"):
        specs = parse_laura_lattice(lattice, "FEA")
    assert math.isclose(sum(e.length for e in specs), sum(e.length for e in parse_laura_lattice(CLARA, "FEA")))


def test_functional_bend_gradient_is_resolved():
    lattice = LAURA(lattice=CLARA)
    bend = lattice["CLA-FEA-MAG-DIP-01"]
    for definitions in (bend.functional_scope.definitions, lattice.sections["FEA"].functional_definitions):
        definitions["test_k1l"] = 0.1
    bend.magnetic.multipoles.K1L.normal = "test_k1l"
    specs = parse_laura_lattice(lattice, "FEA")
    assert [e.k1 for e in specs if e.name == bend.name] == [pytest.approx(0.1 / bend.magnetic.length)]
