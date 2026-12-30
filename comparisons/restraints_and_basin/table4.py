"""20 perturbed one-shot GdOHCO3 starts: Rwp, and how far the atoms end up
from the staged refinement's (min over P212121's equivalent positions)"""

import pandas as pd
from paths import LOGS, RESULTS, done_record
from reference import REF, deviation

files = {
    "least_squares": "r1.csv",
    "slsqp+scaled": "r1.csv",
    "l-bfgs-b+scaled": "r2.csv",
    "bfgs+scaled": "r2.csv",
    "trust-exact+scaled+ftol": "r2.csv",
    "basinhopping": ["r3a.csv", "r3b.csv"],
}
rows = []
for method, f in files.items():
    d = pd.concat(
        [pd.read_csv(RESULTS / x) for x in ([f] if isinstance(f, str) else f)]
    ).query("method == @method")
    for r in d.itertuples():
        start = int(r.example.split("@")[1])
        rec = None
        try:
            rec = done_record(LOGS / f"{r.example}.{method}.jsonl")
        except (StopIteration, FileNotFoundError):
            pass
        dev = deviation(rec["atoms"]) if rec else None
        rows.append(
            {
                "method": method,
                "start": start,
                "status": r.status,
                "rwp": r.rwp,
                "refine_s": r.refine_s,
                "gd_A": None if dev is None else dev[0],
                "max_A": None if dev is None else dev.max(),
            }
        )
d = pd.DataFrame(rows)
best = 1.834 * 1.02
d["solved"] = (d.rwp <= best) & (d.max_A <= 0.2)
d["near"] = (d.rwp <= 2.5) & (d.max_A <= 0.3)
pd.set_option("display.width", 250)


def cellfmt(r):
    return "killed" if r.status != "done" else f"{r.rwp:.2f}% {r.max_A:.2f}Å"


wide = d.assign(c=d.apply(cellfmt, axis=1)).pivot(
    index="start", columns="method", values="c"
)[list(files)]
print(wide.to_string())
print()
print(
    d.groupby("method", sort=False)
    .agg(
        solved=("solved", "sum"),
        near=("near", "sum"),
        finished=("status", lambda s: (s == "done").sum()),
        median_s=("refine_s", "median"),
        gd_correct=("gd_A", lambda a: (a <= 0.1).sum()),
    )
    .loc[list(files)]
    .to_string()
)
print("\nreference (staged) Rwp", REF["rwp"])
print(
    "solved runs: Rwp range",
    d[d.solved].rwp.min(),
    d[d.solved].rwp.max(),
    " max deviation",
    d[d.solved].max_A.max(),
)
print(
    "low Rwp but wrong atoms:",
    d[(d.rwp <= 2.5) & (d.max_A > 0.3)][
        ["method", "start", "rwp", "max_A"]
    ].to_string(),
)
