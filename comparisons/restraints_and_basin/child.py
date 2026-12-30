"""One example refined with one method: every refine_model call in it (also
inside index_and_refine) forced to that method. Appends a JSON line per
refinement step to the log, so a killed run still shows how far it got.
Usage: python child.py EXAMPLE METHOD LOG"""

import contextlib
import io
import json
import os
import sys
import time
import warnings

import global_opt
import oneshot
import restraints
import scaled_minimize

from xrpd_toolbox.fit_engine import examples
from xrpd_toolbox.fit_engine.fitting_core import Model, bind_parameters
from xrpd_toolbox.fit_engine.pattern_refinement import PatternRefinement

example, method, log = sys.argv[1:4]
if "@" in example:  # one_shot_silicon@7: from perturbed start 7
    example, os.environ["START_SEED"] = example.split("@")
if "+repeat" in method:  # refine_model 3 times over
    os.environ["REPEAT"] = "3"
    method = method.replace("+repeat", "")
if "+bumps" in method:
    os.environ["BUMPS"] = "1"
    method = method.replace("+bumps", "+restrained")
if "+restrained" in method:
    os.environ["RESTRAIN"] = "1"
    restraints.install()
method = method.replace("+restrained", "")
if method in global_opt.GLOBAL:
    global_opt.install()
elif "+scaled" in method:
    scaled_minimize.install(stop_at_ftol=method.endswith("+ftol"))
method = method.removesuffix("+ftol").removesuffix("+uncapped").removesuffix("+scaled")
counts = {"evaluations": 0}
seen_warnings: list[str] = []


def write(record):
    with open(log, "a") as f:
        f.write(json.dumps(record) + "\n")


calculate = PatternRefinement.calculate_profile


def counted(self):
    counts["evaluations"] += 1
    return calculate(self)


PatternRefinement.calculate_profile = counted

refine = Model.refine_model


def forced(self, method_=None, **kwargs):
    kwargs.pop("method", None)
    if os.environ.get("UNCAPPED"):
        kwargs.pop("max_nfev", None)
    before, start = counts["evaluations"], time.perf_counter()
    result = refine(self, method, **kwargs)
    r = result[2]
    from xrpd_toolbox.fit_engine.fitting_core import bind_parameters

    table = bind_parameters(self)
    values = table.free_values()
    low, high = table.free_bounds()
    outside = [
        f"{n}={v:.4g}"
        for n, v, a, b in zip(table.free_names, values, low, high, strict=True)
        if v < a or v > b
    ]
    write(
        {
            "step": True,
            "seconds": time.perf_counter() - start,
            "n_parameters": len(r.x),
            "evaluations": counts["evaluations"] - before,
            "nfev": int(getattr(r, "nfev", 0) or 0),
            "njev": int(getattr(r, "njev", 0) or 0),
            "nit": int(getattr(r, "nit", 0) or 0),
            "success": bool(getattr(r, "success", False)),
            "message": str(getattr(r, "message", ""))[:120],
            "rwp": float(self.rwp),
            "outside_bounds": outside[:6],
            "n_outside": len(outside),
        }
    )
    return result


Model.refine_model = forced


def note(message, category, *args, **kwargs):
    text = f"{category.__name__}: {message}"[:150]
    if text not in seen_warnings:
        seen_warnings.append(text)
        write({"warning": text})


warnings.showwarning = note

start = time.perf_counter()
try:
    with contextlib.redirect_stdout(io.StringIO()):
        model = (getattr(examples, example, None) or getattr(oneshot, example))()
    structure = getattr(model.phases[0], "structure", None)
    atoms = (
        [[a.label, *a.xyz.tolist()] for a in structure.atoms]
        if structure is not None
        else None
    )
    cell = list(structure.lattice.cell()) if structure is not None else None
    table = bind_parameters(model)
    bonds = [
        {"i": r.i, "j": r.j, "target": r.target, "d": float(d)}
        for s, rs in restraints.BONDS
        for r, d in zip(rs, restraints.distances(s, rs), strict=True)
    ]
    write(
        {
            "done": True,
            "seconds": time.perf_counter() - start,
            "rwp": float(model.rwp),
            "atoms": atoms,
            "cell": cell,
            "bonds": bonds,
            "parameters": dict(
                zip(table.free_names, table.free_values().tolist(), strict=True)
            ),
        }
    )
except Exception as e:
    import traceback

    frames = [f"{f.name}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__)][
        -8:
    ]
    write(
        {
            "error": f"{type(e).__name__}: {e}"[:60] + " ... " + str(e)[-80:],
            "seconds": time.perf_counter() - start,
            "where": frames,
        }
    )
