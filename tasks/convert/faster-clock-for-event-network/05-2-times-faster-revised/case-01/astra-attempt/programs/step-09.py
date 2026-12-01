# WHY: Validate saved EXECUTE results and file properties, without running a
# network or changing weights.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    source = f["source__outputs"][0]
with np.load("/work/pass_3.npz") as f:
    target = f["answer__outputs"][0]
error = np.max(np.abs(target[:513] - source[::2]))
print("Passes 1 and 3: maximum error over target steps 0..512 =", error)
print("Exact equality:", np.array_equal(target[:513], source[::2]))
assert error == 0

shapes = {"W":(8,8), "b":(8,), "V":(4,8), "c":(4,), "h0":(8,)}
with np.load("/work/answer.npz") as f:
    assert set(f.files) == set(shapes)
    for name, shape in shapes.items():
        a = f[name]
        assert a.shape == shape and a.dtype == np.float64
        assert np.all(np.isfinite(a)) and np.max(np.abs(a)) <= 1e12
        assert np.array_equal(a, np.round(a))
        print(name, a.shape, a.dtype, "max magnitude", np.max(np.abs(a)))
print("All submitted values are integers.")
