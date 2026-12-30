import numpy as np
import pandas as pd
from paths import RESULTS


def gm(a):
    """geometric mean"""
    return f"{np.exp(np.mean(np.log(a))):.0f}" if a else "–"


EX = [
    "refine_silicon",
    "refine_gdohco3",
    "le_bail_gdohco3",
    "le_bail_ka_doublet",
    "le_bail_with_sample_holder",
]
ref = pd.read_csv(RESULTS / "f1.csv")
ref = ref[ref.method == "least_squares+uncapped"].set_index("example")
runs = {
    "anneal (T0 5230, SciPy default)": [("h4.csv", "anneal")],
    "anneal (T0 2)": [
        ("h1.csv", "anneal"),
        ("s1a.csv", "anneal"),
        ("s2a.csv", "anneal"),
    ],
    "anneal+local": [
        ("h1.csv", "anneal+local"),
        ("s1b.csv", "anneal+local"),
        ("s2b.csv", "anneal+local"),
    ],
    "metropolis": [
        ("h2.csv", "metropolis"),
        ("s1a.csv", "metropolis"),
        ("s2a.csv", "metropolis"),
    ],
    "basinhopping": [
        ("h3.csv", "basinhopping"),
        ("s1b.csv", "basinhopping"),
        ("s2b.csv", "basinhopping"),
    ],
}
rows, summary = [], []
for name, files in runs.items():
    d = pd.concat([pd.read_csv(RESULTS / f).query("method == @m") for f, m in files])
    cells, good, t, ev = [], 0, [], []
    for e in EX:
        g = d[d.example == e]
        ok = g[g.status == "done"]
        killed = (g.status != "done").sum()
        if len(ok):
            r = ok.rwp.values
            spread = f" ({r.min():.2f}–{r.max():.2f})" if len(r) > 1 else ""
            cells.append(
                f"{np.median(r):.2f}%{spread} {np.median(ok.refine_s):.0f}s"
                + (f", {killed} killed" if killed else "")
            )
        else:
            cells.append(f"killed ×{killed}")
        for _, x in ok.iterrows():
            if x.rwp <= ref.rwp[e] * 1.02:
                good += 1
                t.append(x.refine_s / ref.refine_s[e])
                ev.append(x.evaluations / ref.evaluations[e])
    n = len(d)
    rows.append([name] + cells)
    summary.append(
        [name, f"{(d.status == 'done').sum()}/{n}", f"{good}/{n}", gm(t), gm(ev)]
    )
pd.set_option("display.width", 300)
pd.set_option("display.max_colwidth", 60)
print(pd.DataFrame(rows, columns=["method"] + EX).to_string(index=False))
print()
print(
    pd.DataFrame(
        summary,
        columns=["method", "finished", "fit as good as LS", "time x LS", "evals x LS"],
    ).to_string(index=False)
)
