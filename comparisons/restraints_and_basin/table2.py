import numpy as np
import pandas as pd
from paths import RESULTS


def gm(a):
    """geometric mean"""
    return f"{np.exp(np.mean(np.log(a))):.1f}" if a else "–"


old = pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob("f[1-6].csv"))])
new = pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob("g[1-6].csv"))])
new = new[~new.method.isin(["tnc+scaled+ftol"])]
d = pd.concat([old, new])
EX = [
    "refine_silicon",
    "refine_gdohco3",
    "le_bail_gdohco3",
    "le_bail_ka_doublet",
    "le_bail_with_sample_holder",
]
ref = d[d.method == "least_squares+uncapped"].set_index("example")


def kind(r):
    e = str(r.error)
    return (
        "killed"
        if r.status.startswith("killed")
        else "no bounds"
        if "support bounds" in e
        else "needs jac"
        if "Jacobian" in e
        else "callback bug"
        if "positional" in e
        else "out of memory"
        if "Memory" in e
        else "peaks>180°"
        if "180" in e
        else "diverged"
    )


def cell(r):
    if r.status != "done":
        return kind(r) + (f" ({r.rwp:.1f}%)" if r.status.startswith("killed") else "")
    return (f"{r.rwp:.2f}%" if r.rwp < 100 else ">100%") + f" {r.refine_s:.1f}s"


base = [
    "least_squares",
    "dogbox",
    "trust-exact",
    "trust-krylov",
    "trust-constr",
    "l-bfgs-b",
    "bfgs",
    "slsqp",
    "cg",
    "trust-ncg",
    "dogleg",
    "tnc",
    "cobyla",
    "nelder-mead",
    "powell",
]
rows, summary = [], []
for b in base:
    for v in (
        ["least_squares+uncapped"]
        if b == "least_squares"
        else [b, b + "+scaled", b + "+scaled+ftol"]
    ):
        g = d[d.method == v].set_index("example")
        if g.empty:
            continue
        rows.append([v] + [cell(g.loc[e]) for e in EX])
        done = g[g.status == "done"]
        good = [e for e in done.index if done.rwp[e] <= ref.rwp[e] * 1.02]
        bounds_ignored = (
            b in ("bfgs", "cg") and v == b
        )  # the original path: out of bounds fits (see the bounds check)
        if bounds_ignored:
            good = [e for e in good if e != "le_bail_ka_doublet"]
        t = [done.refine_s[e] / ref.refine_s[e] for e in good]
        ev = [done.evaluations[e] / ref.evaluations[e] for e in good]
        summary.append(
            [
                v,
                f"{len(done)}/5",
                f"{len(good)}/5",
                gm(t),
                gm(ev),
                int(g.evaluations.sum()),
                round(g.refine_s.sum(), 1),
            ]
        )
pd.set_option("display.width", 300)
print(
    pd.DataFrame(
        rows,
        columns=[
            "method",
            "Si Rietveld",
            "GdOHCO3 Rietveld",
            "GdOHCO3 Le Bail",
            "Ka doublet LB",
            "TbOHCO3+Al LB",
        ],
    ).to_string(index=False)
)
print()
print(
    pd.DataFrame(
        summary,
        columns=[
            "method",
            "finished",
            "fit as good as LS",
            "time x LS",
            "evals x LS",
            "evaluations",
            "refine s",
        ],
    ).to_string(index=False)
)
