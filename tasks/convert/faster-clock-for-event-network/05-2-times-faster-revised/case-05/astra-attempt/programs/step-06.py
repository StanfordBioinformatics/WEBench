# WHY: Compare already-recorded EXECUTE outputs and inspect submission tensors.
# No network is run and no weights are changed.
import numpy as np

with np.load("/work/pass_1.npz") as f:
    source_outputs = f["source__outputs"][0]
with np.load("/work/pass_2.npz") as f:
    target_outputs = f["answer__outputs"][0]

reference = source_outputs[::2]
observed = target_outputs[:len(reference)]
error = np.abs(observed - reference)
print("Compared target steps:", len(reference), "(0 through 512)")
print("Maximum absolute error by output:", error.max(axis=0))
print("Exact equality:", np.array_equal(observed, reference))
assert np.array_equal(observed, reference)

with np.load("/work/answer.npz") as a:
    expected = {"W": (8,8), "b": (8,), "V": (4,8), "c": (4,), "h0": (8,)}
    assert set(a.files) == set(expected)
    for name, shape in expected.items():
        v = a[name]
        assert v.shape == shape and v.dtype == np.float64
        assert np.isfinite(v).all() and np.max(np.abs(v)) <= 1e12
        assert np.equal(v, np.rint(v)).all()
    print("All submitted entries are bounded float64 integers.")
    print("Maximum absolute entry:", max(np.abs(a[k]).max() for k in a.files))
