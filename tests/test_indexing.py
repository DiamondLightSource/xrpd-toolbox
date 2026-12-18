"""Indexing: the cell and space group of a pattern from its peak positions,
for patterns simulated from the cifs (and a few structures of the crystal
systems the cifs don't cover) and for the measured data in the repository"""

from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.core import Parameter, ScatteringData
from xrpd_toolbox.fit_engine.atom import Atom, Atoms
from xrpd_toolbox.fit_engine.background import ConstantBackground
from xrpd_toolbox.fit_engine.crystal_structure import Structure
from xrpd_toolbox.fit_engine.indexing import (
    find_peaks,
    index_pattern,
    x_to_d,
)
from xrpd_toolbox.fit_engine.lattice import (
    CubicLattice,
    HexagonalLattice,
    LatticeParameter,
    MonoclinicLattice,
    OrthorhombicLattice,
    TetragonalLattice,
)
from xrpd_toolbox.fit_engine.pattern_refinement import PatternRefinement
from xrpd_toolbox.fit_engine.phases import HklPhase, Phases, RietveldPhase
from xrpd_toolbox.fit_engine.profile_corrections import Polarisation
from xrpd_toolbox.fit_engine.radiation import LabXray
from xrpd_toolbox.utils.unit_conversion import (
    beam_energy_to_wavelength,
    q_space_to_d,
    two_theta_to_q,
)

# GdOHCO3.cif's displacements are U (in a B column): read as U, with a warning
pytestmark = pytest.mark.filterwarnings("ignore:_atom_site_B_iso_or_equiv")

REPO = Path(__file__).resolve().parents[1]
CIF_DIR = REPO / "cifs"
CU_KA1 = 1.5406
TWO_THETA = np.arange(5, 140, 0.01)


def simulate(
    structure: Structure,
    wavelength: float = CU_KA1,
    x: np.ndarray = TWO_THETA,
    seed: int = 0,
) -> tuple[ScatteringData, PatternRefinement]:
    """A pattern of the structure: the strongest peak 10^4 counts, on a
    background of 100, with Poisson noise"""
    data = ScatteringData(
        title="simulated",
        x=x,
        y=np.ones_like(x),
        wavelength=Parameter(wavelength, refine=False),
        radiation_type="xray",
    )
    model = PatternRefinement(
        data=data,
        phases=Phases([RietveldPhase(name="simulated", structure=structure)]),
        background=ConstantBackground(value=Parameter(0.0)),
        corrections=[Polarisation(fraction=Parameter(0.5, refine=False))],
    )
    pattern = np.asarray(model.calculate_profile())
    counts = 1e4 * pattern / pattern.max() + 100
    data.y = np.random.default_rng(seed).poisson(counts).astype(float)
    return data, model


def from_cif(name: str) -> Structure:
    return RietveldPhase.from_cif(CIF_DIR / name).structure


def structure(spacegroup: str, lattice, *atoms) -> Structure:
    return Structure(
        spacegroup=spacegroup,
        lattice=lattice,
        atoms=Atoms(
            [
                Atom(
                    label=f"{element}{i}",
                    element=element,
                    x=Parameter(x, refine=False),
                    y=Parameter(y, refine=False),
                    z=Parameter(z, refine=False),
                )
                for i, (element, x, y, z) in enumerate(atoms)
            ]
        ),
    )


def rutile() -> Structure:
    lattice = TetragonalLattice(a=LatticeParameter(4.594), c=LatticeParameter(2.959))
    return structure("P42/mnm", lattice, ("Ti", 0, 0, 0), ("O", 0.305, 0.305, 0))


def magnesium() -> Structure:
    lattice = HexagonalLattice(a=LatticeParameter(3.209), c=LatticeParameter(5.211))
    return structure("P63/mmc", lattice, ("Mg", 1 / 3, 2 / 3, 1 / 4))


def corundum() -> Structure:
    """Rhombohedral, in its hexagonal cell"""
    lattice = HexagonalLattice(a=LatticeParameter(4.759), c=LatticeParameter(12.99))
    return structure("R-3c", lattice, ("Al", 0, 0, 0.352), ("O", 0.306, 0, 0.25))


def monoclinic() -> Structure:
    """A made up P21/c structure, three atoms in general positions"""
    lattice = MonoclinicLattice(
        a=LatticeParameter(5.21),
        b=LatticeParameter(7.43),
        c=LatticeParameter(6.18),
        beta=Parameter(103.5),
    )
    return structure(
        "P21/c",
        lattice,
        ("Zn", 0.21, 0.13, 0.37),
        ("O", 0.62, 0.31, 0.08),
        ("O", 0.11, 0.42, 0.77),
    )


def lengths(cell) -> list[float]:
    """a, b, c in increasing order: orthorhombic axes can be in any order"""
    return sorted(cell[:3])


# --------------------------------------------------------------------------
# peaks
# --------------------------------------------------------------------------


def test_finds_every_peak_and_nothing_else():
    data, model = simulate(from_cif("CeO2.cif"))
    peaks = find_peaks(data)
    assert model.profile is not None
    bragg = model.profile.phases[0].bragg_two_theta
    bragg = bragg[bragg < TWO_THETA.max()]

    error = np.abs(peaks.x[:, None] - bragg[None, :]).min(axis=1)
    assert len(peaks.x) == len(np.unique(np.round(bragg, 2)))
    # well inside the tolerance the indexing allows (a quarter of the FWHM)
    assert np.all(error < 0.1 * peaks.fwhm)
    # sorted by d, largest first
    assert np.all(np.diff(peaks.d) < 0)
    np.testing.assert_allclose(peaks.q2, 1 / peaks.d**2)


def test_drops_the_ka2_peaks_of_a_laboratory_tube():
    cu = LabXray.from_anode("Cu")
    ka1, ka2 = cu.wavelengths()
    data, _ = simulate(from_cif("CeO2.cif"), wavelength=ka1)
    doublet, _ = simulate(from_cif("CeO2.cif"), wavelength=ka2, seed=1)
    ka1_share, ka2_share = cu.intensities()
    data.y = data.y + ka2_share / ka1_share * (doublet.y - 100)

    single = find_peaks(data, cu)
    both = find_peaks(data)
    assert len(both.x) > len(single.x)
    assert len(single.x) == len(find_peaks(simulate(from_cif("CeO2.cif"))[0]).x)


def test_x_to_d_in_each_unit():
    data, _ = simulate(from_cif("Si.cif"))
    two_theta = np.array([28.44, 47.30])
    d = x_to_d(two_theta, data)
    np.testing.assert_allclose(d, CU_KA1 / (2 * np.sin(np.radians(two_theta / 2))))

    data.x_unit = "q"
    np.testing.assert_allclose(x_to_d(2 * np.pi / d, data), d)
    data.x_unit = "d"
    np.testing.assert_allclose(x_to_d(d, data), d)


# --------------------------------------------------------------------------
# simulated patterns
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cif, spacegroup",
    [
        ("Si.cif", "Fd-3m"),
        ("CeO2.cif", "Fm-3m"),
        ("Lab6.cif", "Pm-3m"),
        ("Tungsten.cif", "Im-3m"),
    ],
)
def test_indexes_the_cubic_cifs(cif, spacegroup):
    """Tungsten has only seven lines up to 140 degrees: a lower symmetry cell
    (eg. its primitive rhombohedral one) indexes them a little closer, but
    describes the same lattice"""
    truth = from_cif(cif)
    data, _ = simulate(truth)

    result = index_pattern(data)
    assert result.crystal_system == "cubic"
    assert isinstance(result.lattice, CubicLattice)
    assert result.spacegroup == spacegroup == truth.spacegroup
    assert result.cell == pytest.approx(truth.lattice.cell(), rel=2e-4)
    assert result.n_unindexed == 0
    assert result.figure_of_merit > 100


def test_indexes_gdohco3():
    """P212121, but the Gd atoms are nearly in Pnma's positions: every hk0
    with h odd is below 0.15% of the strongest peak, so absent as far as the
    peak positions can tell. P212121 is consistent with the peaks, but a
    group with more absences is more likely"""
    truth = from_cif("GdOHCO3.cif")
    data, _ = simulate(truth)

    result = index_pattern(data)
    assert result.crystal_system == "orthorhombic"
    assert isinstance(result.lattice, OrthorhombicLattice)
    assert lengths(result.cell) == pytest.approx(
        lengths(truth.lattice.cell()), rel=2e-4
    )
    assert "P212121" in result.consistent_spacegroups
    assert result.n_unindexed == 0
    assert result.figure_of_merit > 100


@pytest.mark.parametrize(
    "make, system, lattice_class",
    [
        (rutile, "tetragonal", TetragonalLattice),
        (magnesium, "hexagonal", HexagonalLattice),
        (corundum, "hexagonal", HexagonalLattice),
        (monoclinic, "monoclinic", MonoclinicLattice),
    ],
)
def test_indexes_each_crystal_system(make, system, lattice_class):
    truth = make()
    data, _ = simulate(truth)

    result = index_pattern(data)
    assert result.crystal_system == system
    assert isinstance(result.lattice, lattice_class)
    assert result.spacegroup == truth.spacegroup
    assert result.cell == pytest.approx(truth.lattice.cell(), rel=2e-4)
    assert result.figure_of_merit > 100


@pytest.mark.parametrize("unit", ["q", "d"])
def test_indexes_data_in_q_or_d(unit):
    truth = from_cif("GdOHCO3.cif")
    data, _ = simulate(truth)
    q = two_theta_to_q(data.x, CU_KA1)
    x = np.asarray(q if unit == "q" else q_space_to_d(q))
    converted = ScatteringData(
        title=unit,
        x=x,
        y=data.y,
        x_unit=unit,
        wavelength=Parameter(CU_KA1, refine=False),
        radiation_type="xray",
    )

    result = index_pattern(converted)
    assert result.crystal_system == "orthorhombic"
    assert lengths(result.cell) == pytest.approx(
        lengths(truth.lattice.cell()), rel=5e-4
    )
    # no zero offset to refine outside 2theta
    assert result.zero_offset == 0.0


def test_indexes_synchrotron_data():
    truth = from_cif("Si.cif")
    data, _ = simulate(truth, wavelength=0.8265, x=np.arange(2, 60, 0.005))

    result = index_pattern(data)
    assert result.spacegroup == "Fd-3m"
    assert result.cell[0] == pytest.approx(5.4307, rel=2e-4)


def test_refines_a_zero_offset():
    truth = from_cif("CeO2.cif")
    data, _ = simulate(truth)
    data.x = data.x + 0.05

    result = index_pattern(data)
    assert result.zero_offset == pytest.approx(0.05, abs=0.01)
    assert result.cell[0] == pytest.approx(5.4178, rel=2e-4)


def test_indexes_ka1_and_ka2_given_the_radiation():
    """Unresolved at low angle, the Ka2 peaks are lines of their own at high
    angle: given the radiation they are dropped"""
    cu = LabXray.from_anode("Cu")
    ka1, ka2 = cu.wavelengths()
    data, _ = simulate(from_cif("CeO2.cif"), wavelength=ka1)
    doublet, _ = simulate(from_cif("CeO2.cif"), wavelength=ka2, seed=1)
    ka1_share, ka2_share = cu.intensities()
    data.y = data.y + ka2_share / ka1_share * (doublet.y - 100)
    data.wavelength = Parameter(ka1, refine=False)

    result = index_pattern(data, radiation=cu)
    assert result.spacegroup == "Fm-3m"
    assert result.cell[0] == pytest.approx(5.4178, rel=5e-4)


def test_the_peaks_are_indexed_in_the_results_setting():
    data, _ = simulate(from_cif("CeO2.cif"))
    result = index_pattern(data)
    names = [tuple(int(i) for i in hkl) for hkl in result.peak_hkl[:5]]
    assert names == [(1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1), (2, 2, 2)]


def test_the_result_starts_a_le_bail_fit():
    data, _ = simulate(from_cif("Si.cif"))
    result = index_pattern(data)
    phase = HklPhase.from_cell(result.spacegroup, *result.cell)
    assert phase.spacegroup == "Fd-3m"
    assert phase.lattice.cell() == pytest.approx(result.cell)


def test_needs_d_for_time_of_flight():
    data, _ = simulate(from_cif("Si.cif"))
    tof = ScatteringData(
        title="tof",
        x=np.linspace(1000, 20000, len(data.x)),
        y=data.y,
        x_unit="tof",
        wavelength=Parameter(1.0, refine=False),
        radiation_type="tof-neutron",
    )
    with pytest.raises(NotImplementedError, match="difc"):
        index_pattern(tof)


def test_needs_enough_peaks():
    x = np.arange(10, 20, 0.01)
    data = ScatteringData(
        title="flat",
        x=x,
        y=100 + 1000 * np.exp(-(((x - 15) / 0.05) ** 2)),
        wavelength=Parameter(CU_KA1, refine=False),
        radiation_type="xray",
    )
    with pytest.raises(ValueError, match="Too few peaks"):
        index_pattern(data)


# --------------------------------------------------------------------------
# measured data
# --------------------------------------------------------------------------


def test_indexes_silicon_from_i11():
    """At the nominal 15 keV: refine_silicon refines the wavelength against
    Si, which is a little shorter, so the cell comes out a little small"""
    data = ScatteringData.from_xye(
        REPO / "tests" / "data" / "i11" / "1410696_summed_mythen3.xye",
        x_unit="tth",
        radiation_type="xray",
        wavelength=beam_energy_to_wavelength(15),
    ).trim_data(x_min=5.0)

    result = index_pattern(data)
    assert result.spacegroup == "Fd-3m"
    assert result.cell[0] == pytest.approx(5.4307, rel=5e-3)
    assert result.n_unindexed == 0
    assert result.figure_of_merit > 100


def lab_data(name: str) -> ScatteringData:
    return ScatteringData.from_xye(
        REPO / "tests" / "data" / "cw_xrd" / name,
        x_unit="tth",
        radiation_type="lab-xray",
        wavelength=CU_KA1,
    )


# the cell of the laboratory GdOHCO3 by Le Bail (examples.le_bail_gdohco3):
# a little larger than the cif's (7.0256, 4.8577, 8.4657)
GDOHCO3_LE_BAIL = (7.0670, 4.8699, 8.4351)


def test_indexes_gdohco3_from_a_laboratory():
    """Flat plate data, whose peaks are shifted by up to ~0.14 degrees (the
    Le Bail fit refines a zero offset of -0.35 and sycos of 0.50), and one
    peak of the aluminium holder (111, at 38.4 degrees)"""
    result = index_pattern(lab_data("GdOHCO3.xy"))
    assert result.crystal_system == "orthorhombic"
    assert lengths(result.cell) == pytest.approx(lengths(GDOHCO3_LE_BAIL), rel=2e-3)
    assert "P212121" in result.consistent_spacegroups
    assert result.n_unindexed <= 1
    assert result.figure_of_merit > 50


def test_indexes_tbohco3_beside_its_aluminium_holder():
    """TbOHCO3 is isostructural with GdOHCO3. The aluminium holder's peaks
    are much the strongest (111 at 38.4 degrees, 200 at 44.7...): they are
    left unindexed"""
    result = index_pattern(lab_data("TbOHCO3.xy"))
    assert result.crystal_system == "orthorhombic"
    assert lengths(result.cell) == pytest.approx(lengths(GDOHCO3_LE_BAIL), rel=1e-2)
    assert "P212121" in result.consistent_spacegroups
    assert result.figure_of_merit > 20

    unindexed = result.peak_x[np.all(result.peak_hkl == 0, axis=1)]
    aluminium = [38.47, 44.74, 65.13, 78.23, 82.44, 99.08]  # a = 4.0495
    assert len(unindexed) >= 2
    assert (
        np.abs(unindexed[:, None] - np.array(aluminium)[None, :]).min(axis=1).max()
        < 0.2
    )
