# Refinement methods, global optimisers and restraints

How each `RefineMethod` performs on the examples in `fit_engine/examples.py`.
The comparison adds three things on top, all of them patched into `fitting_core._refine` at runtime
(`patch.py`), so the library code is unchanged:

- **scaled minimize** (`scaled_minimize.py`): `optimize.minimize` given the exact gradient
  `2 Jᵀr` from `_jacobian`, with parameters scaled to unit sensitivity
- **global optimisers** (`global_opt.py`): dual annealing (with and without a local search),
  an annealed Metropolis Monte Carlo, and basin hopping with `least_squares` as its local
  minimiser
- **restraints** (`restraints.py`): bond-distance and anti-bump (minimum-distance) restraints,
  added as extra residuals as GSAS-II does it, so any solver can use them

## Running

Each (example, method) pair runs in its own process. A run is killed after 60 s or at 4 GB.

```
python bench.py out.csv JOBS METHOD [METHOD ...]
EXAMPLES="one_shot_gdohco3@1 one_shot_gdohco3@2" python bench.py out.csv 6 least_squares+bumps
```

- `EXAMPLES`: the examples to run. The default is the five staged examples.
  - `one_shot_silicon` and `one_shot_gdohco3` (in `oneshot.py`) refine every parameter in one call.
  - `name@N` starts from perturbed start N: everything is perturbed, and the GdOHCO3 atoms are
    moved 0.35–1.3 Å.
- Method suffixes:
  - `+scaled`: scaled minimize.
  - `+ftol`: also stop at `least_squares`' ftol rule.
  - `+uncapped`: no `max_nfev` limit.
  - `+restrained`: carbonate bond restraints.
  - `+bumps`: bond restraints plus anti-bump restraints.
  - `+repeat`: call `refine_model` 3 times.
- Environment variables:
  - `BUDGET`: model evaluations per step for the global methods; the GdOHCO3 runs used 40000.
  - `RESTRAINT_WEIGHT`: 10 was used here.
  - `SEED`: random seed for the global methods.

Each run writes one JSON line per refinement step to `logs/`. Its last line holds the final atoms,
cell, bond lengths and parameter values. `results/*.csv` are the tables `bench.py` wrote. The
table scripts read them and print the comparisons:

| script | what | results |
|---|---|---|
| `table.py` | every method on the five staged examples | `f1`–`f6` |
| `table2.py` | scaled minimize against the original methods | `g1`–`g6` |
| `table3.py` | global methods on the staged examples, 3 seeds | `h1`–`h4`, `s*` |
| `table4.py` | GdOHCO3 one-shot, 20 starts, deviation from the staged refinement | `r*` |
| `table5.py results/*.csv` | GdOHCO3 one-shot, 20 starts: no restraints, bonds, bonds + anti-bump | `r*`, `u*`, `v*` |

The silicon one-shot results are in `o*` (from the example's start) and `p*` (20 starts). The
GdOHCO3 runs from perturbed start 1 with every method are in `q*`.

## Findings

- **Staged examples:**
  - `least_squares` (`trf`) is the fastest and most reliable method.
  - The original `minimize` methods are unusable: no gradient, no scaling.
  - With the exact gradient and scaling, `trust-exact` matches `least_squares` on 5 of 5
    examples at 1.5× the time. `bfgs` and `trust-krylov` do so on 4 of 5.
- **Basin hopping** finds the lowest Rwp most often. It costs 10–40× the time of a single
  `least_squares`.
- **GdOHCO3 refined in one shot from 20 drastically perturbed starts:**
  - No method recovers the structure without restraints.
  - The lowest-Rwp results (1.79%, below the staged refinement's 1.83%) are chemically
    impossible, with C–O 0.7 Å and O–O 1.7 Å. Rwp barely constrains the light atoms next to Gd.
  - Bond restraints alone keep the carbonate's shape but let it sit on Gd.
  - With bonds plus anti-bump restraints, basin hopping and `least_squares` ×3 each solve 2 of
    20 starts: Rwp 1.78–1.79%, every atom within 0.4 Å of the CIF.
  - Most remaining failures are correlated profile parameters, not the structure:
    zero offset with `sycos`, and scale with roughness and B.

Run times come from runs made 3–6 at a time on 14 cores, so they're only roughly comparable.
