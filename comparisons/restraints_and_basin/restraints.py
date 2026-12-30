"""Distance restraints as extra residuals: (d - target) / sigma * sqrt(weight)
appended to the profile's weighted residuals, so every solver minimises
chi2_profile + weight * sum(((d - target) / sigma)^2) (GSAS-II's form, its
weight factor 1 by default), and optionally anti-bump terms (see
bump_residuals). d is from atom i to an image of atom j, R[op] @ xyz_j +
T[op] + translation, so a bond's topology is fixed (taken from a known
structure) but not where its atoms are."""

import itertools
import os
from dataclasses import dataclass

import numpy as np

# (structure, residuals(structure) -> array, weight) of each restraint term
ACTIVE: list = []
# (structure, Distances) of the bond restraints, for the log
BONDS: list = []


@dataclass(frozen=True)
class Distance:
    i: int
    j: int
    op: int
    translation: tuple[int, int, int]
    target: float
    sigma: float


def image(structure, j, op, translation):
    rotations, translations = structure.get_symmetry_operations()
    return (
        rotations[op] @ structure.atoms[j].xyz
        + translations[op]
        + np.asarray(translation)
    )


def distances(structure, restraints) -> np.ndarray:
    matrix, atoms = structure.lattice.matrix, structure.atoms
    return np.array(
        [
            np.linalg.norm(
                (image(structure, r.j, r.op, r.translation) - atoms[r.i].xyz) @ matrix
            )
            for r in restraints
        ]
    )


def symbol(element: str) -> str:
    """O2- -> O"""
    return "".join(c for c in element if c.isalpha())


def bonds(structure, rules) -> list[Distance]:
    """a Distance for every pair (and image) of atoms nearer than its rule's
    d_max in structure. rules: {(element, element): (d_max, target, sigma)}"""
    rotations, _ = structure.get_symmetry_operations()
    atoms, found = structure.atoms, []
    for (i, a), (j, b) in itertools.combinations_with_replacement(enumerate(atoms), 2):
        ea, eb = symbol(a.element), symbol(b.element)
        rule = rules.get((ea, eb)) or rules.get((eb, ea))
        if rule is None:
            continue
        d_max, target, sigma = rule
        for op, t in itertools.product(
            range(len(rotations)), itertools.product((-1, 0, 1), repeat=3)
        ):
            r = Distance(i, j, op, t, target, sigma)
            if 0.1 < distances(structure, [r])[0] < d_max and not (i == j and op == 0):
                found.append(r)
    return found


def bond_residuals(restraints):
    """(d - target) / sigma of each restraint"""
    target = np.array([r.target for r in restraints])
    sigma = np.array([r.sigma for r in restraints])
    return lambda structure: (distances(structure, restraints) - target) / sigma


def contacts(structure, rules, exclude=(), reach=2, margin=1.2):
    """every (i <= j, op, translation) of atoms whose elements have a rule
    and that can come nearer than its d_min (x margin, for the cell to
    change) with coordinates in [0, 1], but those in exclude and an atom
    with itself: index arrays i, j, op, t and each one's d_min"""
    rotations, translations = structure.get_symmetry_operations()
    elements = [symbol(a.element) for a in structure.atoms]
    excluded = {(r.i, r.j, r.op, tuple(r.translation)) for r in exclude}
    # |M v| >= smallest singular value of M * |v|
    stretch = np.linalg.svd(structure.lattice.matrix, compute_uv=False).min()
    rows = []
    for i, j in itertools.combinations_with_replacement(range(len(elements)), 2):
        d_min = rules.get((elements[i], elements[j])) or rules.get(
            (elements[j], elements[i])
        )
        if d_min is None:
            continue
        for op, t in itertools.product(
            range(len(rotations)), itertools.product(range(-reach, reach + 1), repeat=3)
        ):
            if (i, j, op, t) in excluded or (i == j and op == 0 and t == (0, 0, 0)):
                continue
            # the box R [0,1]^3 + T + t - [0,1]^3 that image - atom lies in
            r = rotations[op]
            low = np.minimum(r, 0).sum(axis=1) + translations[op] + t - 1
            high = np.maximum(r, 0).sum(axis=1) + translations[op] + t
            nearest = np.linalg.norm(np.maximum(0, np.maximum(low, -high)))
            if stretch * nearest < margin * d_min:
                rows.append((i, j, op, *t, d_min))
    rows = np.array(rows)
    return (
        rows[:, 0].astype(int),
        rows[:, 1].astype(int),
        rows[:, 2].astype(int),
        rows[:, 3:6],
        rows[:, 6],
    )


def _spans(groups):
    """(start, end) of each group once concatenated"""
    ends = np.cumsum([len(g) for g in groups])
    return list(zip(ends - [len(g) for g in groups], ends, strict=True))


def bump_residuals(structure, rules, exclude=(), sigma=0.02):
    """anti-bump: max(0, d_min - d) / sigma for every contact (see contacts),
    so only atoms nearer than their pair's d_min cost anything"""
    i, j, op, t, d_min = contacts(structure, rules, exclude)

    rotations, translations = structure.get_symmetry_operations()
    by_op = [np.flatnonzero(op == k) for k in range(len(rotations))]
    order = np.concatenate(by_op)
    i, j, t, d_min = i[order], j[order], t[order], d_min[order]
    shift = translations[op[order]] + t

    def residuals(structure):
        xyz = np.array([a.xyz for a in structure.atoms])
        moved = [xyz @ r.T for r in rotations]  # each atom by each operation
        images = (
            np.concatenate([moved[k][j[a:b]] for k, (a, b) in enumerate(_spans(by_op))])
            + shift
        )
        d = np.sqrt(np.square((images - xyz[i]) @ structure.lattice.matrix).sum(axis=1))
        return np.maximum(0.0, d_min - d) / sigma

    return residuals


def activate(structure, bond_rules, bump_rules=None, weight=None):
    """restrain structure's bonds as they are now (see bonds) and, with
    bump_rules ({(element, element): d_min}), keep every other contact
    apart (see bump_residuals)"""
    weight = float(os.environ.get("RESTRAINT_WEIGHT", 1)) if weight is None else weight
    found = bonds(structure, bond_rules)
    BONDS.append((structure, found))
    ACTIVE.append((structure, bond_residuals(found), weight))
    if bump_rules:
        ACTIVE.append(
            (structure, bump_residuals(structure, bump_rules, exclude=found), weight)
        )


def residuals() -> np.ndarray:
    return np.concatenate([np.sqrt(w) * f(s) for s, f, w in ACTIVE] or [np.empty(0)])


def _restrained(table, evaluate, jacobian):
    """evaluate and jacobian with the restraints' rows appended (their
    Jacobian by forward differences: they cost no profile)"""
    if not ACTIVE:
        return evaluate, jacobian

    def rows(x):
        table.set_free(x)
        return residuals()

    def evaluate_(x):
        return np.concatenate([evaluate(x), rows(x)])

    def geometry(x):
        table.set_free(x)
        return np.concatenate(
            [
                np.concatenate([[a.xyz for a in s.atoms], s.lattice.matrix]).ravel()
                for s, _, _ in ACTIVE
            ]
        )

    # the refined values that move an atom or change a cell: the restraints'
    # other columns are 0
    x0 = table.free_values()
    h0 = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x0))
    base_geometry = geometry(x0)
    structural = [
        j
        for j in range(len(x0))
        if not np.array_equal(geometry(x0 + h0[j] * np.eye(len(x0))[j]), base_geometry)
    ]
    table.set_free(x0)

    def jacobian_(x):
        profile, base = jacobian(x), rows(x)
        h = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x))
        columns = np.zeros((len(base), len(x)))
        for j in structural:
            shifted = x.copy()
            shifted[j] += h[j]
            columns[:, j] = (rows(shifted) - base) / h[j]
        table.set_free(x)
        return np.vstack([profile, columns])

    return evaluate_, jacobian_


def _transform(source):
    """_refine's _evaluate and _jacobian renamed _profile_*, and the solvers
    given the restrained ones"""
    split = source.index("    def _print_step")
    head = (
        source[:split]
        .replace("_evaluate", "_profile_evaluate")
        .replace("_jacobian", "_profile_jacobian")
    )
    wrap = (
        "    _evaluate, _jacobian = _restrained("
        "table, _profile_evaluate, _profile_jacobian)\n\n"
    )
    return head + wrap + source[split:]


def install():
    import patch

    patch.apply(_transform, _restrained=_restrained)
