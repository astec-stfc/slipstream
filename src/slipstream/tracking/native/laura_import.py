"""Maps LAURA section records into the native element specification used for linac transport. See
docs/modules/tracking/native/laura_import.md."""
from __future__ import annotations

import math
import warnings
from collections.abc import Iterable
from dataclasses import replace

from .lattice_import import ElementSpec, _apply_csrdrift_carry, _parse_params, _split_statements

try:
    from laura.laura import LAURA
    from laura.translator.converters.converter import translate_elements
    from laura.translator.converters.section import SectionLatticeTranslator
    _HAVE_LAURA = True
except ImportError:
    _HAVE_LAURA = False


def parse_laura_lattice(
    machine_module, section_name: str, load_wakes: bool = True, csr_bends: Iterable[str] | None = None,
) -> list[ElementSpec]:
    """Real per-element linac list for ``LinacTracker``, in beamline order -- the LAURA-sourced
    equivalent of ``lattice_import.parse_elegant_lattice``."""
    if not _HAVE_LAURA:
        raise ImportError(
            "parse_laura_lattice needs the optional 'laura'/'laura_lattices' packages "
            "installed (pip install -e <path-to-laura> -e <path-to-laura-lattices>)"
        )
    lattice = machine_module if isinstance(machine_module, LAURA) else LAURA(lattice=machine_module)
    section = lattice.sections[section_name]
    records = SectionLatticeTranslator.from_section(section).to_slipstream()
    elements = translate_elements(list(section.elements.elements.values()), master_lattice=section.master_lattice)

    occurrence_counts: dict[str, int] = {}
    out: list[ElementSpec] = []
    for record in records:
        spec = _to_element_spec(record, elements.get(record.name), load_wakes=load_wakes)
        if spec is None:
            continue
        occurrence_counts[spec.name] = occurrence_counts.get(spec.name, 0) + 1
        out.append(replace(spec, occurrence=occurrence_counts[spec.name]))
    if csr_bends is not None:
        selected = {name.upper() for name in csr_bends}
        unknown = selected - {spec.name for spec in out if spec.kind == "bend"}
        if unknown:
            raise ValueError(f"csr_bends: no bend named {', '.join(sorted(unknown))} in section {section_name!r}")
        out = [replace(spec, csr=spec.name in selected) if spec.kind == "bend" else spec for spec in out]
    return _apply_csrdrift_carry(out)


def _magnet_params(element) -> dict[str, str]:
    """The magnet's own elegant declaration, so its defaults follow LAURA's elegant export."""
    errors = [element.dx, element.dy, element.dz, element.dx_rot, element.dy_rot]
    if element.hardware_type.lower() == "dipole":
        errors.append(element.dz_rot)  # on other magnets the roll error is part of the exported TILT
    if any(errors):
        warnings.warn(f"{element.name}: magnet misalignments are not imported", stacklevel=4)
    return _parse_params(_split_statements(element.to_elegant())[0][1])


def _to_element_spec(r, element, load_wakes: bool) -> ElementSpec | None:
    """One ``SlipstreamElement`` (see ``laura.translator.converters.codes.
    slipstream``) -> one ``ElementSpec``, or ``None`` if it's a zero-length
    no-op (marker/watch/zero-length aperture/etc)."""
    hw = r.hardware_type.lower()
    name = r.name.upper()
    if "quadrupole" in hw:
        return ElementSpec(name, "quad", r.length, k1=r.k1, tilt=float(_magnet_params(element).get("TILT", 0.0)))
    if "sextupole" in hw:
        return ElementSpec(name, "sext", r.length, k2=r.k2, tilt=float(_magnet_params(element).get("TILT", 0.0)))
    if hw == "dipole":
        p = _magnet_params(element)
        sim = element.simulation
        return ElementSpec(
            name, "bend", r.length, angle=r.angle, e1=r.e1, e2=r.e2,
            k1=float(element.k1), k2=float(element.k2), tilt=float(p.get("TILT", 0.0)),  # k1, k2 resolve functional values
            hgap=float(p.get("HGAP", 0.0)), fint=float(p.get("FINT", 0.5)), edge_order=int(p.get("EDGE_ORDER", 1)),
            # from the element, not the text: a CSR-off bend is declared without them and csr_bends may select it
            csr=bool(sim.csr_enable), csr_bins=int(sim.csr_bins), csr_sg_halfwidth=int(sim.smoothing_half_width),
            csr_n_slices=int(p.get("N_SLICES", 1)),
        )
    if hw in ("rfdeflectingcavity", "crabcavity") and float(element.field_amplitude or 0.0) != 0.0:
        raise NotImplementedError(f"{r.name}: powered deflecting and crab cavities are not imported from LAURA")
    if hw == "rfcavity":
        if r.length == 0.0:
            return None
        body_focus_model = r.body_focus_model.lower()
        if body_focus_model not in ("none", "tw1", "srs"):
            body_focus_model = "none"
        wake, wake_x, wake_y = None, None, None
        if load_wakes and r.wakefield_hdf5_path and element.simulation.wakefield_enable is not False:
            wake = _try_wake(r.wakefield_hdf5_path, "Wz")
            wake_x = _try_wake(r.wakefield_hdf5_path, "Wx")
            wake_y = _try_wake(r.wakefield_hdf5_path, "Wy")
        return ElementSpec(
            name, "rf", r.length,
            voltage_V=r.voltage_v, phase_rad=r.phase_deg * math.pi / 180.0,
            frequency_Hz=r.frequency_hz, change_p0=r.change_p0,
            n_kicks=r.n_kicks if r.n_kicks > 0 else 1,
            end1_focus=r.end1_focus, end2_focus=r.end2_focus,
            body_focus_model=body_focus_model,
            wake=wake, transverse_wake_x=wake_x, transverse_wake_y=wake_y,
            cell_length=float(element.cavity.cell_length or 0.0),  # LAURA wake tables are per cell
        )
    if r.length != 0.0:
        return ElementSpec(name, "drift", r.length)
    return None


def _try_wake(path: str, component: str):
    """``wake_from_laura_hdf5(path, component)``, or ``None`` if that
    component isn't present in this particular wake file (e.g. a
    ``LongitudinalWake`` file has no ``Wx``/``Wy``)."""
    from .laura_fields import wake_from_laura_hdf5
    try:
        return wake_from_laura_hdf5(path, component)
    except ValueError:
        return None
