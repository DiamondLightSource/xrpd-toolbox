"""Simulated annealing and Monte Carlo refinement, for benchmarking without
changing the library: install() swaps a minimize branch into
fitting_core._refine (the library's own source otherwise) that runs these
for their method names and scaled_minimize for the rest.

  anneal        scipy dual_annealing, no local search: generalised SA
  anneal+local  dual_annealing with its local search (L-BFGS-B, exact gradient)
  metropolis    annealed Metropolis Monte Carlo, one parameter per move
  basinhopping  scipy basinhopping: Monte Carlo hops, least_squares minima

Each refinement step gets BUDGET model evaluations (Jacobian columns
included), in the scaled parameters of scaled_minimize (a unit step changes
the residuals by about the starting misfit), within BOX of the start."""

import os

import numpy as np
import scaled_minimize
from scipy import optimize

BUDGET = int(os.environ.get("BUDGET", 2000))  # model evaluations per refinement step
BOX = 2.0  # the search box: +- this, in scaled units, about the start
PENALTY = 1e6  # cost where the model can't be calculated (eg. peaks beyond 180)
RELATIVE_T = (0.1, 1e-4)  # Metropolis temperature, as a fraction of cost: start, end
HOP_T = 0.05  # basinhopping: accept a worse minimum with exp(-dF / (HOP_T cost))
# pure annealing's initial_temp: dual_annealing's default (5230) visits too
# widely to improve on the start in 2000 evaluations (tried 50, 2, 0.1)
ANNEAL_T0 = float(os.environ.get("ANNEAL_T0", 2.0))
GLOBAL = {"anneal", "anneal+local", "metropolis", "basinhopping"}


class _BudgetSpentError(Exception):
    """BUDGET evaluations spent"""


INVALID = (ValueError, MemoryError, FloatingPointError, IndexError, OverflowError)


def _safely(after_iteration, x):
    """after_iteration (eg. Le Bail extraction) at x, unless the model can't
    be calculated there (a trial point: eg. its peaks beyond 180 degrees)"""
    try:
        after_iteration(x)
    except INVALID:
        pass


def _global(
    method,
    evaluate,
    jacobian,
    after_iteration,
    x0,
    lower,
    upper,
    ftol,
    evaluations,
    seed=0,
):
    start = evaluations()
    limit = {"n": BUDGET}
    cache, best = {}, {"cost": np.inf, "x": x0.copy()}
    rng = np.random.default_rng(seed)

    def check():
        if evaluations() - start >= limit["n"]:
            raise _BudgetSpentError

    def residual(x):
        if cache.get("x") is not None and np.array_equal(cache["x"], x):
            return cache["r"]
        check()
        try:
            r = np.array(evaluate(x), dtype=float)
            r = r if np.all(np.isfinite(r)) else None
        except INVALID:
            r = None
        cache["x"], cache["r"] = x.copy(), r
        return r

    def jac_at(x):
        """the Jacobian, or 0 if a finite difference step leaves where the
        model can be calculated (a local search from there then stops)"""
        check()
        try:
            return np.array(jacobian(x), dtype=float)
        except INVALID:
            return np.zeros((len(r0), len(x)))

    r0 = residual(x0)
    c0 = float(r0 @ r0) or 1.0
    norms = np.linalg.norm(np.array(jacobian(x0), dtype=float), axis=0)
    s = np.where(norms > 0, np.sqrt(c0) / np.where(norms > 0, norms, 1), 1.0)
    n = len(x0)
    real_lo, real_hi = (lower - x0) / s, (upper - x0) / s
    lo, hi = np.maximum(real_lo, -BOX), np.minimum(real_hi, BOX)
    hi = np.maximum(hi, lo + 1e-12)

    def x_of(z):
        return np.clip(x0 + s * z, lower, upper)

    sweep = {"calls": 0, "improved": False, "busy": False}

    def cost(z):
        x = x_of(z)
        r = residual(x)
        value = PENALTY if r is None else float(r @ r) / c0
        if value < best["cost"]:
            best.update(cost=value, x=x.copy(), z=np.array(z, dtype=float))
            sweep["improved"] = True
        sweep["calls"] += 1
        if sweep["calls"] % n == 0 and sweep["improved"] and not sweep["busy"]:
            refresh()  # each sweep of n evaluations, as an iteration of least_squares
        return value

    def refresh():
        """Le Bail extraction (after_iteration) at the best point: the
        objective changes, so forget the cached and best values"""
        sweep["busy"], sweep["improved"] = True, False
        _safely(after_iteration, best["x"])
        cache.clear()
        best["cost"] = np.inf
        cost(best.get("z", np.zeros(n)))
        sweep["busy"] = False

    def grad(z):
        x = x_of(z)
        r = residual(x)
        if r is None:
            return np.zeros(n)
        return 2 * (jac_at(x).T @ r) * s / c0

    iterations = {"n": 0}
    try:
        if method in ("anneal", "anneal+local"):

            def found(z, f, context):  # a new minimum
                iterations["n"] += 1
                refresh()

            optimize.dual_annealing(
                cost,
                bounds=list(zip(lo, hi, strict=True)),
                x0=np.zeros(n),
                maxfun=BUDGET,
                seed=seed,
                initial_temp=ANNEAL_T0 if method == "anneal" else 5230.0,
                no_local_search=method == "anneal",
                callback=found,
                minimizer_kwargs={"method": "L-BFGS-B", "jac": grad},
            )
        elif method == "metropolis":
            z, f = np.zeros(n), cost(np.zeros(n))
            step = np.full(n, 0.1)
            # the temperature falls geometrically over the budget
            k_total = BUDGET
            while True:
                for _ in range(n):  # a sweep: each parameter, in random order
                    j = rng.integers(n)
                    k = evaluations() - start
                    tau = RELATIVE_T[0] * (RELATIVE_T[1] / RELATIVE_T[0]) ** min(
                        k / k_total, 1
                    )
                    trial = z.copy()
                    trial[j] = trial[j] + step[j] * rng.standard_normal()
                    trial[j] = np.clip(trial[j], lo[j], hi[j])  # stay in the box
                    g = cost(trial)
                    if g <= f or rng.random() < np.exp(-(g - f) / (tau * f)):
                        z, f = trial, g
                        step[j] *= 1.2
                    else:
                        step[j] *= 0.85
                iterations["n"] += 1
                refresh()
                z, f = best["z"].copy(), best["cost"]
        elif method == "basinhopping":

            def local(fun, x0_, args=(), **unused):
                """least_squares from x0_ (in the scaled parameters)"""

                def rz(z):
                    r = residual(x_of(z))
                    return (
                        r
                        if r is not None
                        else np.full(len(r0), np.sqrt(PENALTY * c0 / len(r0)))
                    ) / np.sqrt(c0)

                def jz(z):
                    return jac_at(x_of(z)) * s / np.sqrt(c0)

                z0 = np.clip(x0_, real_lo, real_hi)

                def extract(intermediate_result):  # as least_squares' own path does
                    _safely(after_iteration, x_of(intermediate_result.x))
                    cache.clear()

                result = optimize.least_squares(
                    rz,
                    z0,
                    jac=jz,
                    bounds=(real_lo, np.maximum(real_hi, real_lo + 1e-12)),
                    x_scale="jac",
                    ftol=ftol,
                    callback=extract,
                )
                return optimize.OptimizeResult(
                    x=result.x,
                    fun=cost(result.x),
                    success=result.success,
                    nfev=result.nfev,
                )

            def relative_metropolis(f_new, x_new, f_old, x_old):
                return bool(
                    f_new <= f_old
                    or rng.random() < np.exp(-(f_new - f_old) / (HOP_T * f_old))
                )

            def hopped(z, f, accepted):
                iterations["n"] += 1
                refresh()

            optimize.basinhopping(
                cost,
                np.zeros(n),
                niter=10**6,
                T=1e300,
                stepsize=1 / np.sqrt(n),
                minimizer_kwargs={"method": local},
                accept_test=relative_metropolis,
                callback=hopped,
                seed=seed,
            )
        message = "finished"
    except _BudgetSpentError:
        message = f"budget of {BUDGET} evaluations spent"
    limit["n"] = np.inf  # the final values, and their Jacobian for the covariance
    x = best["x"]
    after_iteration(x)
    cache.clear()
    r = residual(x)
    return optimize.OptimizeResult(
        x=x,
        fun=float(r @ r),
        cost=0.5 * float(r @ r),
        jac=jac_at(x),
        success=True,
        message=message,
        nfev=evaluations() - start,
        nit=iterations["n"],
    )


def _dispatch(
    method,
    evaluate,
    jacobian,
    after_iteration,
    x0,
    lower,
    upper,
    maxiter,
    ftol,
    kwargs,
    evaluations,
):
    if method in GLOBAL:
        seed = int(os.environ.get("SEED", os.environ.get("START_SEED", 0)))
        return _global(
            method,
            evaluate,
            jacobian,
            after_iteration,
            x0,
            lower,
            upper,
            ftol,
            evaluations,
            seed,
        )
    return scaled_minimize._minimize(  # noqa: SLF001 (a sibling script)
        method,
        evaluate,
        jacobian,
        after_iteration,
        x0,
        lower,
        upper,
        maxiter,
        ftol,
        kwargs,
    )


def install():
    import patch

    patch.apply(
        patch.replace_minimize_branch(
            "_dispatch(method, _evaluate, _jacobian, _after_iteration, x0, lower,"
            " upper, maxiter, ftol, kwargs, lambda: step)"
        ),
        _dispatch=_dispatch,
    )
