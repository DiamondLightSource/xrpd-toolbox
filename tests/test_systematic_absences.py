import numpy as np
import pytest

from xrpd_toolbox.fit_engine.crystal_structure import ITC_TABLES
from xrpd_toolbox.fit_engine.reflections import allowed_reflections, generate_h_k_l

HKL = generate_h_k_l(np.array([6, 6, 6]))


def brute_force_allowed(hkl, rotations, translations, seed=0):
    """A reflection is systematically absent iff F(hkl) = 0 for an atom on a
    general position. Two random positions guard against accidental zeros."""
    rng = np.random.default_rng(seed)
    f_abs = np.zeros(len(hkl))
    for _ in range(2):
        xyz = rng.random(3)
        positions = (np.einsum("sij,j->si", rotations, xyz) + translations) % 1.0
        f_abs += np.abs(np.exp(2j * np.pi * hkl @ positions.T).sum(axis=1))
    return f_abs > 1e-6


def is_allowed(hkl, rotations, translations, h):
    index = np.flatnonzero((hkl == h).all(axis=1))[0]
    return bool(allowed_reflections(hkl, rotations, translations)[index])


def test_p21_screw_axis_only_removes_0k0_odd():
    rotations = np.array([np.eye(3), np.diag([-1, 1, -1])], dtype=int)
    translations = np.array([[0, 0, 0], [0, 0.5, 0]])
    hkl = np.array([[0, 1, 0], [0, 2, 0], [1, 1, 1], [1, 0, 1], [0, 3, 0]])

    mask = allowed_reflections(hkl, rotations, translations)

    assert mask.tolist() == [False, True, True, True, False]


@pytest.mark.parametrize(
    "h, allowed",
    [
        ((1, 1, 1), True),
        ((2, 2, 0), True),
        ((4, 0, 0), True),
        ((2, 0, 0), False),  # F-centring
        # 222 is NOT a space-group absence (hhl: h+l=2n). It vanishes in Si only
        # because the atoms sit on the special 8a site - that comes from the
        # structure factor, not from allowed_reflections.
        ((2, 2, 2), True),
        ((4, 2, 0), False),  # d-glide
    ],
)
def test_silicon_fd3m(h, allowed):
    rotations, translations = ITC_TABLES["Fd-3m"].get_rotations_and_translations()
    assert is_allowed(HKL, rotations, translations, h) is allowed


def test_p1_parses_and_allows_everything():
    rotations, translations = ITC_TABLES["P1"].get_rotations_and_translations()
    assert rotations.shape == (1, 3, 3)
    assert allowed_reflections(HKL, rotations, translations).all()


@pytest.mark.parametrize("spacegroup", list(ITC_TABLES.spacegroups))
def test_matches_brute_force_structure_factor(spacegroup):
    rotations, translations = ITC_TABLES[spacegroup].get_rotations_and_translations()

    np.testing.assert_array_equal(
        allowed_reflections(HKL, rotations, translations),
        brute_force_allowed(HKL, rotations, translations),
    )


def test_symmetry_operations_are_parsed_once_and_read_only():
    spacegroup = ITC_TABLES["Fd-3m"]
    rotations, translations = spacegroup.get_rotations_and_translations()
    again = spacegroup.get_rotations_and_translations()
    assert again[0] is rotations
    assert not rotations.flags.writeable
    assert not translations.flags.writeable

    fresh_rotations, fresh_translations = spacegroup._parse_rotations_and_translations()
    assert np.array_equal(rotations, fresh_rotations)
    assert np.array_equal(translations, fresh_translations)
