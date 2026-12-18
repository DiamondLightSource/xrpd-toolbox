"""System test of the indexer on the real powder patterns of the opXRD data set.

For each pattern (see xrpd_toolbox.opxrd) measured with x-rays of a known
wavelength, and whose label gives a cell or a space group to check against,
index it (xrpd_toolbox.fit_engine.indexing.index_pattern, as it is) and
compare the result with the label. Each pattern is one row of a CSV file,
written as it goes:

    python system_tests/index_opxrd.py --limit 20
    python system_tests/index_opxrd.py --labs CNRS USC --limit 50 --shuffle

If the CSV file is there already (eg. the run was stopped or died), the run
carries on from it: the patterns in it are not indexed again, their results
count towards the pass rate and --limit, and new rows are added to it. A
row cut short by the stop is dropped. --restart starts a new file instead.

A pattern has passed when its indexed cell is the cell of one of its labelled
phases (see lattice_comparison) and, if that phase has a space group, the indexed
space group can't be told from it by peak positions (it is one of the
result's equivalent_spacegroups). A phase with only a space group (no cell)
is passed by its space group alone. Mixtures pass if any phase matches: the
indexer finds one cell.

Status of each row:
    passed / failed     compared with the label
    error               the indexer raised (eg. too few peaks)
    unlabelled          indexed (--include-unlabelled), but nothing in the
                        label to compare with
    skipped             not x-rays of a known wavelength, nothing in the label
                        to compare with, or the file couldn't be read. Not
                        written unless --log-skipped (they are quick to find
                        again)

Cells are compared as lattices, whatever their setting: each is reduced
(Selling) and the lengths of its seven shortest lattice vectors (the
Voronoi-relevant ones) compared, so two settings of a lattice (eg. the axes
of an orthorhombic cell permuted, or another choice of monoclinic a and c)
match. A label gives a cell but rarely its centring, so the indexed lattice
matches if any of these is the same lattice (lattice_match says which):

    "conventional"  both cells as they are (eg. both F cubic, conventional)
    "primitive"     the indexed cell's primitive cell (from its centring) and
                    the label's as it is (eg. a monoclinic cell with a = c,
                    which the indexer gives as C-centred orthorhombic)
    "centred"       both primitive, with the indexed cell's centring (two
                    settings of the same centred lattice)

The indexed cell's centring is that of its space group (not the result's
centring: the best cell's before the space group was chosen).

A sub- or supercell is not a match (volume_ratio shows it). shape_deviation
is the cell deviation after scaling the indexed cell to the label's volume:
small when only the scale is off (eg. a wrong wavelength in the label).
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
import traceback
import warnings
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from xrpd_toolbox.fit_engine.crystal_structure import ITC_TABLES
from xrpd_toolbox.fit_engine.indexing import IndexingResult, index_pattern
from xrpd_toolbox.opxrd import OpxrdPattern, OpxrdPhase

REPO = Path(__file__).resolve().parents[1]
OPXRD = REPO.parent / "outputs" / "opxrd"
OUTPUT = REPO / "tests" / "system_test_output" / "opxrd_indexing.csv"

# the largest relative difference between the lengths of two cells' seven
# shortest lattice vectors for them to be the same lattice
CELL_TOLERANCE = 0.01

COLUMNS = [
    "file",
    "lab",
    "status",
    "reason",
    "radiation_type",
    "wavelength",
    "anode",
    "n_points",
    "two_theta_min",
    "two_theta_max",
    "reference_cells",
    "reference_spacegroups",
    "indexed_cell",
    "indexed_spacegroup",
    "crystal_system",
    "centring",
    "figure_of_merit",
    "n_lines",
    "n_unindexed",
    "zero_offset",
    "displacement",
    "matched_phase",
    "cell_match",
    "cell_deviation",
    "lattice_match",
    "shape_deviation",
    "volume_ratio",
    "spacegroup_exact",
    "spacegroup_equivalent",
    "spacegroup_consistent",
    "warnings",
    "seconds",
]


# --------------------------------------------------------------------------
# comparing lattices


def lattice_vectors(cell: Sequence[float]) -> np.ndarray:
    """The cell's axes as rows (Angstrom), a along x and b in the xy plane"""
    a, b, c, alpha, beta, gamma = cell
    alpha, beta, gamma = np.radians([alpha, beta, gamma])
    cx = c * np.cos(beta)
    cy = c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    cz = np.sqrt(max(c**2 - cx**2 - cy**2, 0.0))
    return np.array(
        [
            [a, 0.0, 0.0],
            [b * np.cos(gamma), b * np.sin(gamma), 0.0],
            [cx, cy, cz],
        ]
    )


# the primitive cell of each centring, in terms of the conventional axes
# (rows); R is a rhombohedral lattice on hexagonal axes (obverse)
PRIMITIVE = {
    "P": np.eye(3),
    "A": np.array([[1, 0, 0], [0, 0.5, 0.5], [0, -0.5, 0.5]]),
    "B": np.array([[0.5, 0, 0.5], [0, 1, 0], [-0.5, 0, 0.5]]),
    "C": np.array([[0.5, 0.5, 0], [-0.5, 0.5, 0], [0, 0, 1]]),
    "I": np.array([[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]]),
    "F": np.array([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]),
    "R": np.array([[2, 1, 1], [-1, 1, 1], [-1, -2, 1]]) / 3,
}


def selling_reduced(axes: np.ndarray, max_steps: int = 1000) -> np.ndarray:
    """The Selling-reduced superbase of the lattice of these axes (rows):
    four vectors b1 + b2 + b3 + b4 = 0 with every b_i . b_j <= 0 (i != j)"""
    a, b, c = axes
    vectors = np.array([a, b, c, -(a + b + c)])
    for _ in range(max_steps):
        products = vectors @ vectors.T
        np.fill_diagonal(products, -np.inf)
        i, j = np.unravel_index(np.argmax(products), products.shape)
        # relative to the lengths: tiny positive products are rounding
        if products[i, j] <= 1e-9 * np.trace(vectors @ vectors.T):
            return vectors
        for k in range(4):
            if k not in (i, j):
                vectors[k] += vectors[i]
        vectors[i] = -vectors[i]
    raise RuntimeError(f"Selling reduction of {axes.tolist()} did not converge")


def axes_of(cell: Sequence[float], centring: str = "P") -> np.ndarray:
    """The axes (rows) of the cell's primitive lattice: the cell itself for
    P, else the primitive cell of its centring"""
    return PRIMITIVE[centring] @ lattice_vectors(cell)


def voronoi_lengths(axes: np.ndarray) -> np.ndarray:
    """The sorted lengths of the lattice's seven shortest vectors (up to
    sign): b1..b4 and b1+b2, b1+b3, b2+b3 of its Selling-reduced superbase.
    The same for every basis of the same lattice"""
    b = selling_reduced(axes)
    vectors = [*b, b[0] + b[1], b[0] + b[2], b[1] + b[2]]
    return np.sort(np.linalg.norm(vectors, axis=1))


def cell_volume(cell: Sequence[float]) -> float:
    return float(abs(np.linalg.det(lattice_vectors(cell))))


def deviation(axes: np.ndarray, reference: np.ndarray) -> float:
    """The largest relative difference of the two lattices' seven shortest
    vector lengths: 0 for the same lattice"""
    found, expected = voronoi_lengths(axes), voronoi_lengths(reference)
    return float(np.max(np.abs(found - expected) / expected))


def lattice_comparison(
    cell: Sequence[float], centring: str, reference: Sequence[float]
) -> tuple[str, float]:
    """How the indexed cell (of this centring) best matches the reference
    cell (see the module docstring), and its deviation"""
    pairs = {
        "conventional": (axes_of(cell), axes_of(reference)),
        "primitive": (axes_of(cell, centring), axes_of(reference)),
        "centred": (axes_of(cell, centring), axes_of(reference, centring)),
    }
    deviations = {name: deviation(*pair) for name, pair in pairs.items()}
    best = min(deviations, key=deviations.__getitem__)
    return best, deviations[best]


def shape_deviation(cell: Sequence[float], reference: Sequence[float]) -> float:
    """The deviation of the cells as they are, the indexed one scaled to the
    reference's volume: the shape alone"""
    scale = (cell_volume(reference) / cell_volume(cell)) ** (1 / 3)
    return deviation(scale * axes_of(cell), axes_of(reference))


# --------------------------------------------------------------------------
# checking one pattern


def spacegroup_symbol(number: int) -> str:
    return ITC_TABLES[number].spacegroup


def lattice_centring(spacegroup: str) -> str:
    """The centring of a space group (the first letter of its symbol), which
    the indexed cell is in the setting of"""
    return spacegroup[0]


def score(result: IndexingResult, phases: list[OpxrdPhase], tolerance: float) -> dict:
    """Compare the result with each labelled phase: the best match (a cell
    that matches, then the smallest cell deviation) decides"""
    best: dict | None = None
    for index, phase in enumerate(phases):
        row: dict = {"matched_phase": index}
        if phase.lattice is not None:
            how, cell_deviation = lattice_comparison(
                result.cell, lattice_centring(result.spacegroup), phase.lattice
            )
            row["cell_deviation"] = cell_deviation
            row["lattice_match"] = how if cell_deviation <= tolerance else ""
            row["shape_deviation"] = shape_deviation(result.cell, phase.lattice)
            row["volume_ratio"] = cell_volume(result.cell) / cell_volume(phase.lattice)
            row["cell_match"] = cell_deviation <= tolerance
        if phase.spacegroup:
            symbol = spacegroup_symbol(phase.spacegroup)
            row["spacegroup_exact"] = symbol == result.spacegroup
            row["spacegroup_equivalent"] = symbol in result.equivalent_spacegroups
            row["spacegroup_consistent"] = symbol in result.consistent_spacegroups
        cell_ok = row.get("cell_match", True)
        spacegroup_ok = row.get("spacegroup_equivalent", True)
        row["passed"] = cell_ok and spacegroup_ok
        # a failure is reported against the phase with a cell if there is one
        rank = (
            row["passed"],
            phase.lattice is not None,
            -row.get("cell_deviation", np.inf),
        )
        if best is None or rank > best["_rank"]:
            best = {**row, "_rank": rank}
    assert best is not None
    best.pop("_rank")
    return best


def check(path: Path, root: Path, tolerance: float, include_unlabelled: bool) -> dict:
    """One row of the CSV file for the pattern at path"""
    row: dict = {
        "file": str(path.relative_to(root)),
        "lab": path.relative_to(root).parts[0],
    }
    try:
        pattern = OpxrdPattern.load(path)
    except Exception as error:  # a file the model can't read
        return {**row, "status": "skipped", "reason": f"unreadable: {error!r}"}

    xray = pattern.label.xray_info
    two_theta = np.asarray(pattern.two_theta_values, dtype=float)
    row |= {
        "radiation_type": pattern.radiation_type,
        "wavelength": None if xray is None else xray.wavelength,
        "anode": None if xray is None else xray.anode,
        "n_points": len(two_theta),
        "two_theta_min": float(two_theta.min()) if len(two_theta) else None,
        "two_theta_max": float(two_theta.max()) if len(two_theta) else None,
    }
    phases = pattern.label.reference_phases
    row["reference_cells"] = "; ".join(
        str(tuple(round(v, 4) for v in p.lattice)) for p in phases if p.lattice
    )
    row["reference_spacegroups"] = "; ".join(
        f"{p.spacegroup} ({spacegroup_symbol(p.spacegroup)})"
        for p in phases
        if p.spacegroup
    )
    if not pattern.is_xray:
        return {**row, "status": "skipped", "reason": "no x-ray wavelength"}
    if not phases and not include_unlabelled:
        return {**row, "status": "skipped", "reason": "no cell or space group in label"}

    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = index_pattern(pattern.to_scattering_data(), pattern.radiation())
        except Exception as error:
            return {
                **row,
                "status": "error",
                "reason": f"{type(error).__name__}: {error}",
                "warnings": " | ".join(str(w.message) for w in caught),
                "seconds": round(time.perf_counter() - start, 2),
            }
    row |= {
        "indexed_cell": str(tuple(round(v, 4) for v in result.cell)),
        "indexed_spacegroup": result.spacegroup,
        "crystal_system": result.crystal_system,
        "centring": result.centring,
        "figure_of_merit": round(result.figure_of_merit, 2),
        "n_lines": result.n_lines,
        "n_unindexed": result.n_unindexed,
        "zero_offset": round(result.zero_offset, 4),
        "displacement": round(result.displacement, 4),
        "warnings": " | ".join(str(w.message) for w in caught),
        "seconds": round(time.perf_counter() - start, 2),
    }
    if not phases:
        return {**row, "status": "unlabelled", "reason": "nothing to compare with"}

    comparison = score(result, phases, tolerance)
    passed = comparison.pop("passed")
    if "cell_deviation" in comparison:
        comparison["cell_deviation"] = round(comparison["cell_deviation"], 5)
        comparison["shape_deviation"] = round(comparison["shape_deviation"], 5)
        comparison["volume_ratio"] = round(comparison["volume_ratio"], 4)
    reason = "" if passed else _failure_reason(comparison)
    return {
        **row,
        **comparison,
        "status": "passed" if passed else "failed",
        "reason": reason,
    }


def _failure_reason(comparison: dict) -> str:
    reasons = []
    if comparison.get("cell_match") is False:
        reasons.append("cell differs")
    if comparison.get("spacegroup_equivalent") is False:
        reasons.append("space group differs")
    return ", ".join(reasons)


# --------------------------------------------------------------------------
# the run


def report(row: dict) -> str:
    """The row for the console: the status, then the cell and space group
    the label expects and the ones the indexer found"""
    lines = [f"{row['status']:7s} {row['file']}  {row.get('reason', '')}".rstrip()]
    lines.append(
        f"      expected: cell {row.get('reference_cells') or 'not labelled'}"
        f"  |  space group {row.get('reference_spacegroups') or 'not labelled'}"
    )
    if row.get("indexed_cell"):
        details = [f"M{row['n_lines']} = {row['figure_of_merit']}"]
        if row.get("cell_deviation") not in (None, ""):
            details.append(f"deviation {100 * float(row['cell_deviation']):.2f}%")
            details.append(f"volume ratio {row['volume_ratio']}")
        lines.append(
            f"      found:    cell {row['indexed_cell']}"
            f"  |  space group {row['indexed_spacegroup']}"
            f" ({row['crystal_system']})  |  {', '.join(details)}"
        )
    return "\n".join(lines)


STATUSES = ("passed", "failed", "error", "unlabelled", "skipped")


def earlier_rows(output: Path) -> list[dict]:
    """The complete rows of the CSV file of an earlier run (none if there is
    no file): a row cut short (the run stopped as it was written) has no
    known status, or is missing its last columns, and is dropped"""
    if not output.exists():
        return []
    with open(output, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        last = (reader.fieldnames or [None])[-1]
        return [
            row
            for row in reader
            if row.get("status") in STATUSES and row.get(last) is not None
        ]


def tally(counts: Counter[str]) -> str:
    """The pass rate so far: of the patterns compared with their label
    (passed or failed), and of every one indexed (errors too)"""
    passed = counts["passed"]
    compared = passed + counts["failed"]
    attempted = compared + counts["error"]

    def rate(total: int) -> str:
        return f"{100 * passed / total:.1f}%" if total else "-"

    return (
        f"pass rate {rate(compared)} ({passed}/{compared} compared)  |  "
        f"{rate(attempted)} counting the {counts['error']} errors as failures "
        f"({passed}/{attempted})"
    )


def pattern_files(
    root: Path, labs: Sequence[str] | None, shuffle: bool, seed: int
) -> Iterator[Path]:
    """Every pattern file under root (or under root/lab for each of labs)"""
    folders = [root / lab for lab in labs] if labs else [root]
    files = sorted(f for folder in folders for f in folder.rglob("*.json"))
    if shuffle:
        random.Random(seed).shuffle(files)
    yield from files


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=OPXRD, help="the opXRD folder")
    parser.add_argument(
        "--labs", nargs="*", help="sub-folders to check (eg. CNRS HKUST/HKUST-A)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="stop when this many patterns have been indexed, counting those "
        "in the CSV file from an earlier run",
    )
    parser.add_argument("--shuffle", action="store_true", help="in random order")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="the CSV file")
    parser.add_argument("--tolerance", type=float, default=CELL_TOLERANCE)
    parser.add_argument(
        "--include-unlabelled",
        action="store_true",
        help="index patterns with nothing to compare with too",
    )
    parser.add_argument(
        "--log-skipped", action="store_true", help="write skipped patterns too"
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="start a new CSV file, rather than carrying on from the one there",
    )
    args = parser.parse_args(argv)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    previous = [] if args.restart else earlier_rows(args.output)
    done = {row["file"] for row in previous}
    counts: Counter[str] = Counter(row["status"] for row in previous)
    indexed = sum(row["status"] != "skipped" for row in previous)
    if previous:
        print(f"Carrying on from {args.output}: {len(previous)} patterns done")
        print(f"      so far:   {tally(counts)}", flush=True)
    if args.limit is not None and indexed >= args.limit:
        print(f"Already {indexed} indexed: --limit {args.limit} reached")
        return 0

    # rewritten with the rows read (dropping a row cut short, and taking any
    # new columns), by replacing it: a stop meanwhile loses nothing
    rewritten = args.output.with_suffix(".csv.tmp")
    with open(rewritten, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(previous)
    os.replace(rewritten, args.output)

    with open(args.output, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, extrasaction="ignore")
        for path in pattern_files(args.root, args.labs, args.shuffle, args.seed):
            if str(path.relative_to(args.root)) in done:
                continue
            try:
                row = check(path, args.root, args.tolerance, args.include_unlabelled)
            except Exception:  # a bug here, not in the indexer: report and go on
                row = {
                    "file": str(path.relative_to(args.root)),
                    "status": "error",
                    "reason": "system test: " + traceback.format_exc(limit=1),
                }
            counts[row["status"]] += 1
            if row["status"] != "skipped" or args.log_skipped:
                writer.writerow(row)
                file.flush()
            if row["status"] != "skipped":
                indexed += 1
                print(f"{indexed:5d} {report(row)}", flush=True)
                print(f"      running:  {tally(counts)}", flush=True)
                if args.limit is not None and indexed >= args.limit:
                    break

    print(f"\n{tally(counts)}, {counts['skipped']} skipped; written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
