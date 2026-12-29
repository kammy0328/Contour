"""12/26: two functions shared the name _line_kernel (the armpit's, 11/22, and the forehead's, 11/28); the later one replaced the earlier, and the
arm's own line was judged by a 0/1 line across the arm instead of the mean along it. No module-level name is defined twice."""
import ast
from pathlib import Path

import numpy as np

from contour.retouch import engine as E


def test_the_armpits_kernel_is_a_mean_along_the_vertical_at_0():
    k = E._line_kernel(21.0, 0.0)
    assert k.dtype == np.float32 and abs(float(k.sum()) - 1.0) < 1e-5
    ys, xs = np.nonzero(k)
    assert np.ptp(ys) >= 18 and np.ptp(xs) == 0                    # (from the picture's vertical: a hanging arm)
    k90 = E._line_kernel(21.0, 90.0)
    ys, xs = np.nonzero(k90)
    assert np.ptp(xs) >= 18 and np.ptp(ys) == 0


def test_the_foreheads_structuring_element_keeps_its_own_meaning():
    k = E._forehead_line_se(21, 0.0)
    assert k.dtype == np.uint8 and set(np.unique(k)) == {0, 1}
    ys, xs = np.nonzero(k)
    assert np.ptp(xs) >= 18 and np.ptp(ys) == 0                    # (from the horizontal)


def test_no_module_level_name_is_defined_twice():
    root = Path(E.__file__).resolve().parents[1]
    bad = []
    for f in sorted(root.rglob("*.py")):
        seen = {}
        for n in ast.parse(f.read_text(encoding="utf-8")).body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                seen.setdefault(n.name, []).append(n.lineno)
        bad += [(f.name, k, v) for k, v in seen.items() if len(v) > 1]
    assert not bad, bad
