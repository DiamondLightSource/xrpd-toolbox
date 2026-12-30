"""20 perturbed one-shot GdOHCO3 starts, by restraints (none, bonds, bonds+bumps):
Rwp, how far each atom ends from the cif's (min over
P212121's equivalent positions, see table4) and the shortest O-O and C-O
contacts. Usage: python table5.py csv [csv...]"""

import sys

import numpy as np
import pandas as pd
from paths import LOGS, done_record
from reference import CIF, deviation, shortest

rows = []
for f in sys.argv[1:]:
    for r in pd.read_csv(f).itertuples():
        rec = done_record(LOGS / f"{r.example}.{r.method}.jsonl")
        dev = deviation(rec["atoms"], CIF) if rec else np.full(6, np.nan)
        restraint = (
            "bonds+bumps"
            if "+bumps" in r.method
            else "bonds"
            if "+restrained" in r.method
            else "none"
        )
        rows.append(
            {
                "method": r.method.replace("+restrained", "").replace("+bumps", ""),
                "restraints": restraint,
                "start": int(r.example.split("@")[1]) if "@" in r.example else 0,
                "status": r.status,
                "rwp": r.rwp,
                "refine_s": r.refine_s,
                "gd_A": dev[0],
                "max_A": np.nanmax(dev),
                "oo": shortest(rec["atoms"], "O", "O") if rec else np.nan,
                "co": shortest(rec["atoms"], "C", "O") if rec else np.nan,
            }
        )
d = pd.DataFrame(rows)
d["solved"] = (d.rwp <= 1.834 * 1.02) & (d.max_A <= 0.4)
d["low_rwp"] = d.rwp <= 2.5
d["gd_ok"] = d.gd_A <= 0.1
d["atoms_ok"] = d.max_A <= 0.4
d["impossible"] = (d.oo < 2.0) | (d.co < 1.1)
pd.set_option("display.width", 250)
summary = d.groupby(["method", "restraints"], sort=False).agg(
    finished=("status", lambda s: (s == "done").sum()),
    solved=("solved", "sum"),
    rwp_le_2_5=("low_rwp", "sum"),
    gd_ok=("gd_ok", "sum"),
    atoms_ok=("atoms_ok", "sum"),
    impossible=("impossible", "sum"),
    median_rwp=("rwp", "median"),
    median_s=("refine_s", "median"),
)
print(summary.to_string())
print()


def cellfmt(r):
    return "killed" if r.status != "done" else f"{r.rwp:.2f}% {r.max_A:.2f}A"


print(
    d[d.restraints == d.restraints.iloc[0]]
    .assign(c=d.apply(cellfmt, axis=1))
    .pivot(index="start", columns="method", values="c")
    .to_string()
)
