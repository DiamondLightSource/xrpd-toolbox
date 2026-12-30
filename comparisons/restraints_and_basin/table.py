import numpy as np
import pandas as pd
from paths import RESULTS

d = pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob("f[1-6].csv"))])
short = {
    "refine_silicon": "Si Rietveld",
    "refine_gdohco3": "GdOHCO3 Rietveld",
    "le_bail_gdohco3": "GdOHCO3 Le Bail",
    "le_bail_ka_doublet": "Ka doublet Le Bail",
    "le_bail_with_sample_holder": "TbOHCO3+Al Le Bail",
}
d["ex"] = d.example.map(short)
ref = d[d.method == "least_squares"].set_index("example")


def cell(r):
    if r.status.startswith("killed"):
        return f"killed (at {r.rwp:.1f}%)" if r.rwp == r.rwp else "killed"
    if r.status == "error":
        e = str(r.error)
        kind = (
            "no bounds"
            if "support bounds" in e
            else "needs jac"
            if "Jacobian" in e
            else "callback bug"
            if "positional" in e
            else "out of memory"
            if "Memory" in e
            else "peaks >180°"
            if "180" in e
            else "crash"
        )
        return f"{kind}"
    rwp = f"{r.rwp:.2f}" if r.rwp < 1000 else f"{r.rwp:.0e}"
    return f"{rwp}% {r.refine_s:.1f}s"


wide = d.assign(c=d.apply(cell, axis=1)).pivot(index="method", columns="ex", values="c")
order = list(dict.fromkeys(d.method))
wide = wide.loc[order, list(short.values())]
pd.set_option("display.width", 300)
print(wide.to_string())
print()
rows = []
for m, g in d.groupby("method", sort=False):
    g = g.set_index("example")
    done = g[g.status == "done"]
    good = [e for e in done.index if done.rwp[e] <= ref.rwp[e] * 1.02]
    t = [done.refine_s[e] / ref.refine_s[e] for e in good]
    ev = [done.evaluations[e] / ref.evaluations[e] for e in good]
    rows.append(
        dict(
            method=m,
            finished=f"{len(done)}/5",
            **{"same or better fit": f"{len(good)}/5"},
            **{
                "time × least_squares": f"{np.exp(np.mean(np.log(t))):.1f}"
                if t
                else "–",
                "evaluations × least_squares": f"{np.exp(np.mean(np.log(ev))):.1f}"
                if ev
                else "–",
            },
            iterations=int(g.njev.sum() if g.nit.sum() == 0 else g.nit.sum()),
            evaluations=int(g.evaluations.sum()),
            refine_s=round(g.refine_s.sum(), 1),
            peak_gb=g.peak_gb.max(),
        )
    )
print(pd.DataFrame(rows).to_string(index=False))
