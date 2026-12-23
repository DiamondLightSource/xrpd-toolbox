"""Structure.to_cif: a structure written as a cif reads back the same"""

from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.fit_engine.crystal_structure import Structure
from xrpd_toolbox.fit_engine.phases import RietveldPhase

CIF_DIR = Path(__file__).resolve().parents[1] / "cifs"


# GdOHCO3.cif has U in its B column (see read_b_iso)
@pytest.mark.filterwarnings("ignore:_atom_site_B_iso_or_equiv")
@pytest.mark.parametrize("cif", sorted(CIF_DIR.glob("*.cif")), ids=lambda p: p.stem)
def test_a_written_cif_reads_back_the_same(cif: Path, tmp_path: Path):
    structure = Structure.load_from_cif(cif)
    structure.lattice.a.set_value(float(structure.lattice.a) * 1.01)  # refined
    structure.to_cif(tmp_path / "out.cif")
    read = Structure.load_from_cif(tmp_path / "out.cif")

    assert read.spacegroup == structure.spacegroup
    assert read.name == structure.name
    np.testing.assert_allclose(read.lattice.cell(), structure.lattice.cell())
    np.testing.assert_allclose(read.positions, structure.positions, atol=1e-6)
    np.testing.assert_allclose(read.occupancies, structure.occupancies)
    np.testing.assert_allclose(read.b_iso_array, structure.b_iso_array, atol=1e-6)
    for read_atom, atom in zip(read.atoms, structure.atoms, strict=True):
        assert (read_atom.label, read_atom.element) == (atom.label, atom.element)
        if atom.u_aniso is None:
            assert read_atom.u_aniso is None
        else:
            assert read_atom.u_aniso is not None
            np.testing.assert_allclose(
                read_atom.u_aniso.value, atom.u_aniso.value, atol=1e-6
            )
    expected = structure.calculate_reflections(1.0).intensities
    # absent reflections (eg. Si 222) are rounding noise, ~1e-30
    np.testing.assert_allclose(
        read.calculate_reflections(1.0).intensities,
        expected,
        rtol=1e-5,
        atol=1e-12 * np.max(expected),
    )


def test_a_rietveld_phase_writes_its_structure(tmp_path: Path):
    phase = RietveldPhase.from_cif(CIF_DIR / "Si.cif")
    cif = phase.to_cif(tmp_path / "Si.cif")
    assert cif == phase.structure.to_cif()
    assert (tmp_path / "Si.cif").read_text() == cif
