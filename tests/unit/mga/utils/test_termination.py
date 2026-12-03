import time
from types import SimpleNamespace

from mga.utils import termination as term


def test_maxiter():
    crit = term.Maxiter(3)
    assert [crit() for _ in range(4)] == [False, False, False, True]


def test_timeout_perf():
    crit = term.Timeout(0.02, how="perf")
    assert crit() is False
    time.sleep(0.03)
    assert crit() is True


def test_fixed_value():
    obj = SimpleNamespace(val=5.0, population=SimpleNamespace(vesa=2.0))
    c_max = term.FixedValue(target_value=4.0, maximize=True, attribute="val")
    c_min = term.FixedValue(target_value=6.0, maximize=False, attribute="val")
    c_pop = term.FixedValue(target_value=3.0, maximize=True, attribute="vesa", attribute_in_population=True)

    assert c_max(obj) is True
    assert c_min(obj) is True
    assert c_pop(obj) is False


def test_arithmetic_stagnation():
    crit = term.ArithmeticStagnation(niter=2, improvement=0.5, maximize=False)
    assert crit(10.0) is False  # inf -> 10.0 (good)
    assert crit(9.0) is False   # delta=1.0 >= 0.5
    assert crit(8.9) is False   # delta=0.1 < 0.5 (i=1)
    assert crit(8.8) is True    # delta=0.1 < 0.5 (i=2)


def test_gradient_stagnation():
    crit = term.GradientStagnation(window=2, improvement=0.5, maximize=False)
    assert crit(10.0) is False
    assert crit(9.9) is False
    assert crit(9.8) is True  # avg improvement over window=2 is (10.0 - 9.8)/2 = 0.1 < 0.5


def test_multi_convergence():
    c_or = term.MultiConvergence([term.Maxiter(1), term.Maxiter(5)], how="or")
    assert c_or(None) is False
    assert c_or(None) is True

    c_and = term.MultiConvergence([term.Maxiter(1), term.Maxiter(2)], how="and")
    assert c_and(None) is False
    assert c_and(None) is False
    assert c_and(None) is True
