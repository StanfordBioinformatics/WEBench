# WHY: Inspect scipy's vendored HiGHS binding to see whether I can build an LP once and re-solve with modified objectives (warm-started) for fast bound-tightening LPs. No network involved.
import numpy as np, time, inspect
import scipy.optimize._highspy as hp
print(dir(hp))
try:
    from scipy.optimize._highspy import _core
    names = dir(_core)
    print(len(names), [n for n in names if not n.startswith('__')][:200])
    H = getattr(_core, "_Highs", None) or getattr(_core, "Highs", None)
    print("Highs class:", H)
    if H is not None:
        meth = [n for n in dir(H) if not n.startswith('__')]
        print(len(meth), meth)
except Exception as e:
    print("ERR", type(e).__name__, e)
