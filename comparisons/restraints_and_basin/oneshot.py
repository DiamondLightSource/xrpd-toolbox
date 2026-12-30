"""refine_silicon's model and starting values, refined in one go: every
parameter its refinement steps refine (not the texture, microstructure and
U_aniso checks), all at once. Its docstring: from the starting values this
falls into a false minimum (Rwp ~11%)"""

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.background import ChebyshevBackground
from xrpd_toolbox.fit_engine.examples import REPO
from xrpd_toolbox.fit_engine.pattern_refinement import PatternRefinement
from xrpd_toolbox.fit_engine.peak_shape_functions import FCJPseudoVoigt
from xrpd_toolbox.fit_engine.phases import Phases, RietveldPhase
from xrpd_toolbox.fit_engine.profile_corrections import Polarisation, SampleDisplacement
from xrpd_toolbox.fit_engine.radiation import SynchrotronXray
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData


def perturb(model, seed):
    """another plausible start, about as far off as the example's own (which
    is 0.5% off in wavelength, 0.2 degrees in zero and displacement, 7x in
    scale): wavelength x (1 +- 0.5%), zero and displacements +- 0.2 degrees,
    scale x 10^+-1, B in [0, 2], the peak shape x 10^+-0.5"""
    import numpy as np

    rng = np.random.default_rng(seed)
    phase, irf = model.phases[0], model.irf
    displacement = model.get_correction(SampleDisplacement)
    wavelength = model.data.radiation.wavelength
    wavelength.set_value(float(wavelength) * (1 + rng.uniform(-0.005, 0.005)))
    for p in (model.zero_offset, displacement.perpendicular, displacement.parallel):
        p.set_value(rng.uniform(-0.2, 0.2))
    phase.scale.set_value(float(phase.scale) * 10 ** rng.uniform(-1, 1))
    phase.structure.atoms[0].b_iso.set_value(rng.uniform(0, 2))
    for p in (irf.u, irf.w, irf.x, irf.y, irf.s_l):
        p.set_value(float(p) * 10 ** rng.uniform(-0.5, 0.5))


def one_shot_silicon() -> PatternRefinement:
    # the model as examples.refine_silicon builds it
    data = ScatteringData.from_xye(
        REPO / "tests" / "data" / "i11" / "1410696_summed_mythen3.xye",
        x_unit="tth",
        radiation=SynchrotronXray.from_energy(15),
    )
    data = data.trim_data(x_min=5.0)
    irf = FCJPseudoVoigt()
    phase = RietveldPhase.from_cif(REPO / "cifs" / "Si.cif")
    model = PatternRefinement(
        data=data,
        background=ChebyshevBackground.estimate(data.x, data.y, degree=21),
        phases=Phases([phase]),
        irf=irf,
        corrections=[
            Polarisation(fraction=Parameter(0.95, refine=False, bounds=[0, 1])),
            SampleDisplacement(),
        ],
    )
    silicon = phase.structure.atoms[0]
    displacement = model.get_correction(SampleDisplacement)
    import os

    if os.environ.get("START_SEED"):
        perturb(model, int(os.environ["START_SEED"]))
    model.refine_none()
    model.refine_parameters(
        phase.scale,
        model.data.radiation,
        model.zero_offset,
        model.background,
        silicon.b_iso,
        irf.u,
        irf.w,
        irf.x,
        irf.y,
        irf.s_l,
        displacement.perpendicular,
        displacement.parallel,
    )
    model.refine_model(verbose=False)
    return model


def perturb_gdohco3(model, seed):
    """another start, everything off by about as much as the example's start
    is from its refined values (lattice +- 0.5%, zero +- 0.1 deg, shifts and
    asymmetry +- 0.2, scale x 10^+-1, peak widths x 10^+-0.5, texture r in
    [0.7, 1.4], roughness p in [0.1, 0.9] and q x 10^+-0.5, B in [0, 2]),
    and the atoms drastically: every coordinate moved by 0.05 to 0.15 of the
    cell (0.35 to 1.3 A), away from the cell's edges if it would cross one
    (the coordinates are bounded to [0, 1], see Atom)"""
    import numpy as np

    from xrpd_toolbox.fit_engine.profile_corrections import (
        MarchDollase,
        SurfaceRoughness,
        SystematicShifts,
    )

    rng = np.random.default_rng(seed)
    phase, irf = model.phases[0], model.irf
    lattice = phase.structure.lattice
    for p in (lattice.a, lattice.b, lattice.c):
        p.set_value(float(p) * (1 + rng.uniform(-0.005, 0.005)))
    model.zero_offset.set_value(rng.uniform(-0.1, 0.1))
    shifts = model.get_correction(SystematicShifts)
    for p in (shifts.sycos, shifts.sysin, irf.p1, irf.p2):
        p.set_value(rng.uniform(-0.2, 0.2))
    phase.scale.set_value(float(phase.scale) * 10 ** rng.uniform(-1, 1))
    for p in (irf.u, irf.w, irf.x, irf.y):
        p.set_value(float(p) * 10 ** rng.uniform(-0.5, 0.5))
    texture = next(c for c in phase.corrections if isinstance(c, MarchDollase))
    texture.r.set_value(rng.uniform(0.7, 1.4))
    roughness = model.get_correction(SurfaceRoughness)
    roughness.p.set_value(rng.uniform(0.1, 0.9))
    roughness.q.set_value(float(roughness.q) * 10 ** rng.uniform(-0.5, 0.5))
    for atom in phase.structure.atoms:
        atom.b_iso.set_value(rng.uniform(0, 2))
        for p in (atom.x, atom.y, atom.z):
            shift = rng.choice([-1, 1]) * rng.uniform(0.05, 0.15)
            value = float(p) + shift
            p.set_value(value if 0 <= value <= 1 else float(p) - shift)


# C-O 1.28 and O-O 2.22 A (so O-C-O 120 deg): a planar carbonate; sigmas as
# GSAS-II's defaults for bonds and angles
CARBONATE = {("C", "O"): (1.5, 1.28, 0.01), ("O", "O"): (2.3, 2.22, 0.02)}

# anti-bump minimum distances, each below the cif's shortest such contact
# (Gd-O 2.28, Gd-C 2.89 as the carbonate chelates Gd, O-O 2.65 and C-O 2.83
# not bonded, Gd-Gd 3.80, C-C 3.74)
BUMPS = {
    ("Gd", "O"): 2.15,
    ("Gd", "C"): 2.7,
    ("O", "O"): 2.5,
    ("C", "O"): 2.5,
    ("Gd", "Gd"): 3.5,
    ("C", "C"): 3.0,
}


def one_shot_gdohco3() -> PatternRefinement:
    """examples.refine_gdohco3's model, with every parameter its steps refine
    refined at once (roughness too, which the example fixes after its step);
    from perturb_gdohco3's start if START_SEED is set"""
    import os

    from xrpd_toolbox.fit_engine.peak_shape_functions import TCHZ
    from xrpd_toolbox.fit_engine.profile_corrections import (
        MarchDollase,
        SurfaceRoughness,
        SystematicShifts,
        UnpolarisedXrays,
    )
    from xrpd_toolbox.fit_engine.radiation import LabXray

    data = ScatteringData.from_xye(
        REPO / "tests" / "data" / "cw_xrd" / "GdOHCO3.xy",
        x_unit="tth",
        radiation=LabXray.from_anode("Cu", ka2=False),
    )
    irf = TCHZ()
    phase = RietveldPhase.from_cif(REPO / "cifs" / "GdOHCO3.cif")
    model = PatternRefinement(
        data=data,
        background=ChebyshevBackground.estimate(data.x, data.y, degree=21),
        phases=Phases([phase]),
        irf=irf,
        corrections=[UnpolarisedXrays, SystematicShifts(), SurfaceRoughness()],
    )
    texture = MarchDollase(axis=(0, 1, 0))
    phase.corrections.append(texture)
    if os.environ.get("RESTRAIN"):  # the carbonate's bonds, as the cif has them
        import restraints

        restraints.activate(
            phase.structure, CARBONATE, BUMPS if os.environ.get("BUMPS") else None
        )
    if os.environ.get("START_SEED"):
        perturb_gdohco3(model, int(os.environ["START_SEED"]))
    shifts, roughness = (
        model.get_correction(SystematicShifts),
        model.get_correction(SurfaceRoughness),
    )
    model.refine_none()
    model.refine_parameters(
        phase.scale,
        model.zero_offset,
        model.background,
        phase.structure.lattice,
        irf.u,
        irf.w,
        irf.x,
        irf.y,
        shifts.sycos,
        shifts.sysin,
        irf.p1,
        irf.p2,
        texture.r,
        roughness.p,
        roughness.q,
    )
    phase.structure.atoms.refine_xyz()
    phase.structure.atoms.refine_b_isos()
    for _ in range(int(os.environ.get("REPEAT", 1))):
        model.refine_model(verbose=False)
    return model
