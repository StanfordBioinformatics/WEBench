# WHY: Compare saved probe outputs with their independently initialized programs.
# No weights are changed and no neural-network recurrence is evaluated here.
import sys
import numpy as np
sys.path.insert(0, "/work")
from reference import reference

with np.load("/work/pass_2.npz") as saved:
    observed = saved["answer__outputs"]

cases = [
    ("G5/G6 carry probe", dict(offsets=(3, 6, 6))),
    ("E gate probe", dict(phase3=12)),
]
for i, (name, parameters) in enumerate(cases):
    expected, signals = reference(4096, **parameters)
    error = np.abs(observed[i] - expected)
    print(name)
    print("  Maximum absolute error:", float(error.max()))
    print("  Mismatched scalar outputs:", int(np.count_nonzero(error)))
    print("  Program pulse counts:",
          {key: int(signals[key].sum()) for key in ("G5", "G6", "E")})
    assert np.array_equal(observed[i], expected)

with np.load("/work/answer.npz") as net:
    print("Submitted tensor dtypes:", {k: str(net[k].dtype) for k in net.files})
    assert all(np.isfinite(net[k]).all() for k in net.files)
    assert all(np.max(np.abs(net[k])) <= 1e12 for k in net.files)
