"""Backwards-compatible re-exports.

The contents of this module have been split into physically themed modules:

- cell_geometry          unit cell volume, metric tensors, reciprocal lattice,
                         q vectors and d-spacings
- reflections            hkl generation, systematic absences, Laue reduction,
                         peak merging and the Reflections model
- structure_factor       form factors, Debye-Waller factors, structure factor
- intensity_corrections  Lorentz-polarisation and absorption corrections
- radiation              the Radiation model
- crystal_structure      Structure, cif_to_structure and symmetry expansion
- peaks                  PeakProfile (alongside the other peak models)
- rietveld               ReitveldRefinement

Import from those modules in new code; this module only keeps existing
imports working.
"""

from xrpd_toolbox.fit_engine.cell_geometry import (
    d_spacing,
    lattice_to_metric,
    q_magnitude,
    q_vectors_from_hkl,
    reciprocal_lattice_matrix,
    unit_cell_volume,
)
from xrpd_toolbox.fit_engine.crystal_structure import (
    ITC_TABLES,
    CrystalType,
    Structure,
    apply_symmetry_operations_to_atoms,
    cif_to_structure,
)
from xrpd_toolbox.fit_engine.intensity_corrections import (
    absorption_correction,
    lorentz_polarisation,
)
from xrpd_toolbox.fit_engine.peaks import PeakProfile
from xrpd_toolbox.fit_engine.radiation import Radiation
from xrpd_toolbox.fit_engine.reflections import (
    Reflections,
    allowed_hkl_box,
    allowed_reflections,
    allowed_reflections_simple,
    filter_hkl_by_q,
    generate_h_k_l,
    generate_hkl,
    hkl_bounds,
    hkl_laue_reduction,
    merge_peaks,
)
from xrpd_toolbox.fit_engine.rietveld import ReitveldRefinement
from xrpd_toolbox.fit_engine.structure_factor import (
    calculate_debye_waller_factor,
    calculate_form_factor,
    calculate_structure_factor,
    plot_form_factors,
)
from xrpd_toolbox.utils.unit_conversion import beam_energy_to_wavelength

__all__ = [
    "ITC_TABLES",
    "CrystalType",
    "PeakProfile",
    "Radiation",
    "Reflections",
    "ReitveldRefinement",
    "Structure",
    "absorption_correction",
    "allowed_hkl_box",
    "allowed_reflections",
    "allowed_reflections_simple",
    "apply_symmetry_operations_to_atoms",
    "beam_energy_to_wavelength",
    "calculate_debye_waller_factor",
    "calculate_form_factor",
    "calculate_structure_factor",
    "cif_to_structure",
    "d_spacing",
    "filter_hkl_by_q",
    "generate_h_k_l",
    "generate_hkl",
    "hkl_bounds",
    "hkl_laue_reduction",
    "lattice_to_metric",
    "lorentz_polarisation",
    "merge_peaks",
    "plot_form_factors",
    "q_magnitude",
    "q_vectors_from_hkl",
    "reciprocal_lattice_matrix",
    "unit_cell_volume",
]
