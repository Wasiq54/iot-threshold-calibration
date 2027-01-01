"""Known-answer tests for src/s10_level.py (amendment 09). Written before the script. Run: .venv/bin/python -I tests/test_s10_level.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import s10_level as L  # noqa: E402

n = 0


def ok(c, m):
    global n
    assert c, m
    n += 1


ok(len(L.GRID) == 41 and L.GRID[20] == 1.0 and np.isclose(L.GRID[0], .01) and np.isclose(L.GRID[-1], 100), "grid")
ok(np.allclose(np.diff(np.log10(L.GRID)), .1), "grid spacing")
ok(L.sym(np.array([.01]), 1e12, .01)[0] < 1e-9, "error zero at target")
ok(np.isclose(L.sym(np.array([.1]), 1e15, .01)[0], 1) and np.isclose(L.sym(np.array([.001]), 1e15, .01)[0], 1), "symmetric")
ok(np.isclose(L.sym(np.array([0.]), 1000, .01)[0], 1), "never alarm, n_e = 1000: |log10(.001/.01)| = 1")
ev = np.arange(1., 101.)
F = L.fpr_grid(ev, np.array([50., 100.]), np.array([.5, 1., 2.]))
ok(np.allclose(F, [[.75, .5, 0], [.5, 0, 0]]), "fpr strict >")
# leave-one-out choice of c: rows devices, cols grid (3 values: .5, 1, 2)
g = np.array([.5, 1., 2.])
E = np.array([[0., 9, 9], [9, 9, 0], [9, 9, 0]])
ok(L.loo_c(E, g).tolist() == [2, 0, 0] or L.loo_c(E, g)[0] == 2, "device 0 ignores its own row")
ok(L.loo_c(np.array([[0., 5, 5], [5, 0, 5], [5, 0, 5]]), g)[0] == 1, "loo picks c of the others")
ok(L.loo_c(np.ones((4, 3)), g).tolist() == [1, 1, 1, 1], "ties go to c closest to 1")
ok(L.wq([np.arange(1., 101)], .01) == 99., "weighted quantile, one unit")
a, b = np.arange(1., 101), np.full(10000, 1000.)
ok(L.wq([a, b], .5) == 100., "equal device weight: half the mass is device a, whatever its size")
ok(L.wq([a, b], .75) == 50., "weight inside device a")
D = -np.arange(1., 10)
ok(L.decide(D, 7) == "diversity helps" and L.decide(-D, 7) == "one device is better", "both directions")
ok(L.decide(np.array([-1., 2, -3, 4, -5, 6, -7, 8, -9]), 7) == "not shown", "mixed")
ok(L.decide(np.array([-9., -8, -7, -6, -5, -4, 1, 2, 3]), 7) == "not shown", "6 of 9 is not enough")
ok(L.decide(np.zeros(9), 7) == "not shown", "all ties")
print(f"{n} tests PASS")
