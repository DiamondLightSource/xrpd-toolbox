"""Worked examples, on the data and cifs in the repository (also run as
tests, see tests/test_examples.py): Rietveld refinements of silicon and of
GdOHCO3, and a Le Bail fit of GdOHCO3, each step by step."""

from pathlib import Path

import numpy as np

from xrpd_toolbox.core import Parameter, ParameterArray, ScatteringData
from xrpd_toolbox.fit_engine.background import ChebyshevBackground
from xrpd_toolbox.fit_engine.indexing import index_and_refine
from xrpd_toolbox.fit_engine.pattern_refinement import PatternRefinement
from xrpd_toolbox.fit_engine.peak_shape_functions import TCHZ, FCJPseudoVoigt
from xrpd_toolbox.fit_engine.phases import HklPhase, Phases, RietveldPhase
from xrpd_toolbox.fit_engine.profile_corrections import (
    MarchDollase,
    Microstructure,
    Polarisation,
    SampleDisplacement,
    SurfaceRoughness,
    SystematicShifts,
    UnpolarisedXrays,
)
from xrpd_toolbox.opxrd import OpxrdPattern
from xrpd_toolbox.utils.unit_conversion import beam_energy_to_wavelength

REPO = Path(__file__).resolve().parents[3]


def refine_silicon() -> PatternRefinement:
    """Silicon (I11, MYTHEN, 15 keV) refined step by step, adding a few
    parameters at a time: refining everything at once from the starting
    values falls into a false minimum (Rwp ~11%)"""
    data = ScatteringData.from_xye(
        REPO / "tests" / "data" / "i11" / "1410696_summed_mythen3.xye",
        x_unit="tth",
        radiation_type="xray",
        wavelength=Parameter(value=beam_energy_to_wavelength(15), bounds=[0, np.inf]),
    )
    # below ~3 deg the data is direct beam / beamstop scatter, which no
    # smooth background can follow. Si 111 is at ~15 deg
    data = data.trim_data(x_min=5.0)

    irf = FCJPseudoVoigt()
    phase = RietveldPhase.from_cif(REPO / "cifs" / "Si.cif")
    model = PatternRefinement(
        data=data,
        background=ChebyshevBackground.estimate(data.x, data.y, degree=21),
        phases=Phases([phase]),
        irf=irf,
        # I11 scatters in the vertical plane, perpendicular to the
        # (horizontal) polarisation of the synchrotron beam
        corrections=[
            Polarisation(fraction=Parameter(0.95, refine=False, bounds=[0, 1])),
            SampleDisplacement(),
        ],
    )
    silicon = phase.structure.atoms[0]

    def step(*parameters) -> None:
        """Refine these too (with everything from the earlier steps)"""
        model.refine_parameters(*parameters)
        model.refine_model(verbose=False)
        print(f"{list(parameters)} Rwp {model.rwp:.3f}%")

    # Si is a wavelength standard: in a cubic cell the peak positions only
    # depend on wavelength / a, so the two can't both be refined. a stays
    # at the CIF's value (set it to the certified value of the standard
    # used) and the wavelength is refined. Si sits on a special position
    # (no coordinates to refine) and its occupancy is 1
    model.refine_none()

    step(phase.scale)
    step(
        model.data.wavelength,
        model.zero_offset,
        model.background,
    )
    step(silicon.b_iso)
    step(irf.u, irf.w, irf.x, irf.y)
    # the asymmetry from axial divergence. H/L is fixed: it is strongly
    # correlated with S/L
    step(irf.s_l)
    # the sample displacement also absorbs smooth errors in the MYTHEN
    # angle calibration, so the wavelength is only as good as that
    displacement = model.get_correction(SampleDisplacement)
    step(
        displacement.perpendicular,
        displacement.parallel,
    )

    # a check: a capillary of a cubic powder has no texture, so the
    # March-Dollase r should refine back to ~1 (for a cubic phase any axis
    # will do). Started off 1, where for a cubic phase it can't move (see
    # MarchDollase). Given to the phase: texture belongs to one phase
    texture = MarchDollase(axis=(0, 0, 1))
    texture.r.set_value(0.9)
    phase.corrections.append(texture)
    step(texture.r)
    model.fix_parameters(texture)

    # a check: a standard has no sample broadening, so with the IRF's
    # Lorentzian widths fixed the crystallites should refine to very large
    # and the strain to ~0 (the instrument is all the width)
    microstructure = Microstructure(
        size=Parameter(10_000, bounds=[1, np.inf]),
        strain=Parameter(1e-5, bounds=[0, np.inf]),
    )
    phase.corrections.append(microstructure)
    model.fix_parameters(irf.x, irf.y)
    step(microstructure.size, microstructure.strain)
    model.fix_parameters(microstructure)

    # B -> anisotropic U: on Si's site (-43m) U is isotropic, which the
    # site symmetry constraints enforce as soon as U is set (U22 = U33 =
    # U11, U12 = U13 = U23 = 0), so U11 refines to B / 8 pi^2
    b_iso = float(silicon.b_iso)
    silicon.u_aniso = ParameterArray.from_array(
        [b_iso / (8 * np.pi**2)] * 3 + [0, 0, 0], refine=False
    )
    silicon.b_iso.set_value(0.0)
    step(silicon.u_aniso)

    print(model.get_refinement_parameters())
    return model


def refine_gdohco3() -> PatternRefinement:
    """Gadolinium carbonate hydroxide, GdOHCO3 (P212121), from laboratory
    Cu K-alpha1 data (Bragg-Brentano), refined step by step against the
    ICSD structure (Tahara et al., Z. Kristallogr. 222, 326 (2007))"""
    data = ScatteringData.from_xye(
        REPO / "tests" / "data" / "cw_xrd" / "GdOHCO3.xy",
        wavelength=1.5406,  # Cu K-alpha1: a laboratory source, fixed
        x_unit="tth",
        radiation_type="xray",
    )

    irf = TCHZ()
    phase = RietveldPhase.from_cif(REPO / "cifs" / "GdOHCO3.cif")
    model = PatternRefinement(
        data=data,
        background=ChebyshevBackground.estimate(data.x, data.y, degree=21),
        phases=Phases([phase]),
        irf=irf,
        corrections=[
            # an unpolarised laboratory beam (no monochromator)
            UnpolarisedXrays,
            # flat plate aberrations: displacement and transparency
            SystematicShifts(),
            SurfaceRoughness(),
        ],
    )
    atoms = phase.structure.atoms
    gadolinium = atoms[0]

    def step(*parameters) -> None:
        """Refine these too (with everything from the earlier steps)"""
        model.refine_parameters(*parameters)
        model.refine_model(verbose=False)
        print(f"{len(model.free_parameters())} free, Rwp {model.rwp:.3f}%")

    model.refine_none()

    step(phase.scale)
    step(model.zero_offset, model.background)
    step(phase.structure.lattice)
    step(irf.u, irf.w, irf.x, irf.y)
    shifts = model.get_correction(SystematicShifts)
    step(shifts.sycos, shifts.sysin)
    # Berar-Baldinozzi asymmetry, mostly from axial divergence
    step(irf.p1, irf.p2)
    # weak preferred orientation in the flat plate, along b* (of [100],
    # [010] and [001], [010] fits best): r > 1 is fewer crystallites than
    # at random with b along the scattering vector
    texture = MarchDollase(axis=(0, 1, 0))
    phase.corrections.append(texture)
    step(texture.r)
    # Gd scatters most of the X-rays (Z = 64): its position first
    gadolinium.refine_xyz()
    step()
    # surface roughness, which in a flat plate of a strongly absorbing
    # sample otherwise drives B to 0. It and B are almost fully
    # correlated: refine it with B at the cif's values, then fix it
    roughness = model.get_correction(SurfaceRoughness)
    step(roughness.p, roughness.q)
    model.fix_parameters(roughness)
    gadolinium.refine_b_iso()
    step()
    # then C and O: X-rays see them much less than Gd, so they are less
    # well determined - compare the shifts with the single crystal structure
    atoms.refine_xyz()
    step()
    atoms.refine_b_isos()
    step()

    print(model.get_refinement_parameters())
    return model


def le_bail_gdohco3() -> PatternRefinement:
    """The GdOHCO3 data again, as if its structure were unknown: a Le Bail
    fit from the space group and cell alone, eg. to refine the cell from
    indexing or to extract intensities for structure solution. It fits better
    than the Rietveld refinement: every peak has an intensity of its own.

    Le Bail needs a good start (see HklPhase): a cell as accurate as indexing
    gives (here the Rietveld refinement's, to two decimals), broad peaks to
    begin with, and a smooth background (degree 12 rather than 21: with free
    intensities a wiggly background trades off against the peaks, and
    the fit stalls at Rwp ~7%)"""
    data = ScatteringData.from_xye(
        REPO / "tests" / "data" / "cw_xrd" / "GdOHCO3.xy",
        wavelength=1.5406,
        x_unit="tth",
        radiation_type="xray",
    )

    irf = TCHZ()
    irf.w.set_value(0.05)  # broad peaks, to catch the observed ones
    phase = HklPhase.from_cell("P 21 21 21", 7.08, 4.88, 8.45, name="GdOHCO3")
    model = PatternRefinement(
        data=data,
        background=ChebyshevBackground.estimate(data.x, data.y, degree=12),
        phases=Phases([phase]),
        irf=irf,
        # only corrections that move or shape peaks: the extracted intensities
        # absorb intensity corrections (polarisation, texture...)
        corrections=[SystematicShifts()],
    )

    def step(*parameters) -> None:
        """Refine these too (with everything from the earlier steps)"""
        model.refine_parameters(*parameters)
        model.refine_model(verbose=False)
        print(f"{len(model.free_parameters())} free, Rwp {model.rwp:.3f}%")

    model.refine_none()
    assert phase.intensities is not None

    # the intensities are extracted throughout (fix them to freeze them)
    step(phase.intensities, model.zero_offset, model.background, irf.w)
    step(phase.lattice)
    # then narrow the peaks to their true shape
    step(irf.u)
    step(irf.x, irf.y)
    shifts = model.get_correction(SystematicShifts)
    step(shifts.sycos, shifts.sysin)
    step(irf.p1, irf.p2)

    print(model.get_refinement_parameters())
    return model


def le_bail_ka_doublet() -> PatternRefinement:
    """A laboratory Cu pattern (opXRD HKUST/HKUST-B/pattern_460, outside the
    repository) indexed and Le Bail fitted at both Ka1 and Ka2 (see LabXray):
    every reflection gives a peak at each, Ka2 at half Ka1's intensity, and
    then that intensity is refined too. When written: Rwp 12.2% (11.9% with
    Ka2's intensity refined, to 0.504), against 47.5% with Ka1 alone"""
    pattern = OpxrdPattern.load(
        REPO.parent / "outputs" / "opxrd" / "HKUST" / "HKUST-B" / "pattern_460.json"
    )
    radiation = pattern.radiation()
    assert radiation is not None  # its label gives Cu Ka1 and Ka2
    data = pattern.to_scattering_data(title="HKUST-B pattern_460")
    model = index_and_refine(data, radiation=radiation)

    ka2 = radiation.lines[1].relative_intensity
    model.refine_parameters(ka2)
    model.refine_model(verbose=False, plot=False, max_nfev=20)
    print(f"Ka2 / Ka1 = {float(ka2):.3f}, Rwp {model.rwp:.2f}%")
    return model


if __name__ == "__main__":
    OUTPUTS = REPO.parent / "outputs"

    le_bail_ka_doublet()

    # model = refine_silicon()
    # OUTPUTS.mkdir(exist_ok=True)
    # model.save(OUTPUTS / "silicon.toml")
    # PatternRefinement.load(OUTPUTS / "silicon.toml").plot()

    model = refine_gdohco3()
    model.save(OUTPUTS / "GDOHCO3.toml")
    model.plot()

    # model = le_bail_gdohco3()
    # model.save(OUTPUTS / "GDOHCO3_lebail.toml")
    # model.plot()

    # model = le_bail_ka_doublet()  # Cu Ka1 + Ka2
    # model.save(OUTPUTS / "pattern_460_ka_doublet.toml")

    model.phases[0].to_cif(OUTPUTS / "gdohco3.cif")
