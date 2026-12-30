"""fitting_core._refine with a usable minimize branch, for benchmarking
without changing the library: install() swaps it in. The least_squares
branch and everything around it are the library's own code (its source,
taken with inspect); only the minimize branch is replaced by _minimize."""

import numpy as np
from scipy import optimize

# minimize methods that take no derivatives, or need a Hessian, or take bounds
DERIVATIVE_FREE = {"nelder-mead", "powell", "cobyla", "cobyqa"}
NEEDS_HESSIAN = {
    "dogleg",
    "trust-exact",
    "trust-ncg",
    "trust-krylov",
    "trust-constr",
    "newton-cg",
}
TAKES_BOUNDS = {
    "nelder-mead",
    "powell",
    "l-bfgs-b",
    "tnc",
    "slsqp",
    "trust-constr",
    "cobyla",
    "cobyqa",
}


STOP_AT_FTOL = False  # also stop as least_squares does (see install)


def _minimize(
    method, evaluate, jacobian, after_iteration, x0, lower, upper, maxiter, ftol, kwargs
):
    """minimize sum(r^2), scaled:
    - each parameter so that a unit step changes the residuals by about
      the starting misfit: x = x0 + s z, s_j = |r0| / |J_j| (least_squares'
      x_scale="jac", made dimensionless)
    - the objective to 1 at the start: cost = r.r / r0.r0
    with the exact gradient 2 (J s)^T r / r0.r0 and, for methods that need
    one, the Gauss-Newton Hessian 2 (J s)^T (J s) / r0.r0. Bounds are given
    to the methods that take them; for the others x is clipped to them (the
    gradient is then 0 along a clipped parameter)."""
    cache = {}

    def residual(x):
        if cache.get("rx") is None or not np.array_equal(cache["rx"], x):
            cache["rx"], cache["r"] = x.copy(), evaluate(x).copy()
        return cache["r"]

    def jac_of(x):
        if cache.get("jx") is None or not np.array_equal(cache["jx"], x):
            r = residual(x)
            cache["jx"], cache["j"] = x.copy(), jacobian(x).copy()
            cache["rx"], cache["r"] = x.copy(), r  # jacobian's shifted calls moved last
        return cache["j"]

    r0 = residual(x0)
    c0 = float(r0 @ r0) or 1.0
    norms = np.linalg.norm(jac_of(x0), axis=0)
    s = np.where(norms > 0, np.sqrt(c0) / np.where(norms > 0, norms, 1), 1.0)
    clip = method not in TAKES_BOUNDS

    def x_of(z):
        x = x0 + s * z
        return np.clip(x, lower, upper) if clip else x

    def free(z):  # dx/dz: 0 where clipped
        x = x0 + s * z
        return s * ((x >= lower) & (x <= upper)) if clip else s

    def fun(z):
        r = residual(x_of(z))
        return float(r @ r) / c0

    def grad(z):
        x = x_of(z)
        return 2 * (jac_of(x).T @ residual(x)) * free(z) / c0

    def hess(z):
        js = jac_of(x_of(z)) * free(z)
        return 2 * (js.T @ js) / c0

    last = {"cost": 1.0}

    def callback(intermediate_result):  # this name: SciPy passes an OptimizeResult
        # an OptimizeResult, but tnc passes the values themselves
        z = np.asarray(getattr(intermediate_result, "x", intermediate_result))
        after_iteration(x_of(z))
        if (
            STOP_AT_FTOL
            and method not in DERIVATIVE_FREE
            and not np.array_equal(z, last.get("z", 0 * z))
        ):
            last["z"] = z.copy()
            cost = fun(z)
            if 0 <= last["cost"] - cost <= ftol * last["cost"]:
                raise StopIteration  # a step lowered cost by less than ftol of it
            last["cost"] = min(cost, last["cost"])  # interior point methods can rise

    options = dict(kwargs.pop("options", {}))
    if maxiter is not None:
        options["maxiter"] = maxiter
    extra = {}
    if method not in DERIVATIVE_FREE:
        extra["jac"] = grad
    if method in NEEDS_HESSIAN:
        extra["hess"] = hess
    if not clip:
        extra["bounds"] = list(zip((lower - x0) / s, (upper - x0) / s, strict=True))
    result = optimize.minimize(
        fun,
        np.zeros_like(x0),
        method=method,
        options=options,
        callback=callback,
        **extra,
        **kwargs,
    )
    x = x_of(np.asarray(result.x, dtype=float))
    r = residual(x)
    # as least_squares returns them, for the covariance (see _covariance)
    result.x, result.fun, result.cost, result.jac = (
        x,
        float(r @ r),
        0.5 * float(r @ r),
        jac_of(x),
    )
    return result


def install(stop_at_ftol=False):
    """stop_at_ftol: gradient methods also stop when an iteration lowers the
    cost by less than ftol of it (least_squares' rule), not only by SciPy's
    own tolerances"""
    global STOP_AT_FTOL
    STOP_AT_FTOL = stop_at_ftol
    import patch

    patch.apply(
        patch.replace_minimize_branch(
            "_minimize(method, _evaluate, _jacobian, _after_iteration, x0, lower,"
            " upper, maxiter, ftol, kwargs)"
        ),
        _minimize=_minimize,
    )
