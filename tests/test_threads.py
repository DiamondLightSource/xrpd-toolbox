import numpy as np
import pytest
from threadpoolctl import threadpool_info

from xrpd_toolbox.core import Parameter, ParameterArray, XYEData
from xrpd_toolbox.fit_engine import fitting_core
from xrpd_toolbox.fit_engine.fitting_core import Model, auto_threads


class Polynomial(Model[XYEData]):
    coefficients: ParameterArray = ParameterArray.from_array([0.0, 1.0])
    offset: Parameter = Parameter(value=0.0)

    def calculate_profile(self):
        return float(self.offset) + np.polynomial.polynomial.polyval(
            self.data.x, np.asarray(self.coefficients)
        )


def make_model(n_coefficients: int = 2) -> Polynomial:
    x = np.linspace(-1, 1, 500)
    data = XYEData(title="poly", x=x, y=1 + 2 * x - x**2, e=np.full_like(x, 0.1))
    return Polynomial(
        data=data, coefficients=ParameterArray.from_array(np.zeros(n_coefficients))
    )


def blas_threads() -> set[int]:
    return {
        info["num_threads"] for info in threadpool_info() if info["user_api"] == "blas"
    }


@pytest.fixture
def many_cpus(monkeypatch):
    monkeypatch.setattr(fitting_core.os, "cpu_count", lambda: 64)


def test_few_parameters_use_few_threads(many_cpus):
    assert auto_threads(1) == 1
    assert auto_threads(15) == 1
    assert auto_threads(16) == 2
    assert auto_threads(49) == 2
    assert auto_threads(50) == fitting_core.AUTO_MAX_THREADS
    assert auto_threads(5000) == fitting_core.AUTO_MAX_THREADS


def test_never_more_threads_than_cpus(monkeypatch):
    monkeypatch.setattr(fitting_core.os, "cpu_count", lambda: 1)
    assert auto_threads(500) == 1


def test_threads_setting():
    model = make_model()
    assert model.threads is None
    model.threads = 8
    assert model.threads == 8
    assert "threads" not in model.model_dump()  # not saved
    with pytest.raises(ValueError):
        model.threads = 0


@pytest.mark.parametrize("threads", [None, 1, 2])
def test_refinement_runs_with_the_chosen_number_of_threads(threads, many_cpus):
    if not blas_threads():
        pytest.skip("no BLAS thread pool found")

    model = make_model(n_coefficients=3)
    model.threads = threads
    expected = threads or auto_threads(4)  # 3 coefficients + the offset

    seen: list[set[int]] = []
    before = blas_threads()
    model.refine_model(verbose=False, callback=lambda x: seen.append(blas_threads()))

    assert seen and all(s == {expected} for s in seen)
    # the limit only lasts for the refinement
    assert blas_threads() == before


def test_copy_keeps_the_thread_setting():
    model = make_model()
    model.threads = 3
    _, copied, _ = model.refine_model(verbose=False, copy_model=True)
    assert copied.threads == 3
