# WHY: Analyze saved EXECUTE measurements and inspect submission bounds.
# This does not run a network or modify its weights.
import numpy as np
with np.load("/work/pass_1.npz") as data:
    source = data["source__outputs"]
with np.load("/work/pass_3.npz") as data:
    target = data["answer__outputs"]
print("Exact equality:",np.array_equal(source,target))
print("Maximum error per test state:",np.abs(source-target).max(axis=(1,2)))
assert np.array_equal(source,target)
with np.load("/work/answer.npz") as data:
    for key in data.files:
        a = data[key]
        print(key, a.shape, a.dtype, "maximum magnitude",np.max(np.abs(a)))
        assert a.dtype == np.float64
        assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1e12
