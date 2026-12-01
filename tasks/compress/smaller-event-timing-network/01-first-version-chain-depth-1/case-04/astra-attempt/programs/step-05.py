# WHY: Compare outputs returned by EXECUTE and audit the submitted arrays;
# neither network is run here, and no weights are fitted or changed.
import numpy as np

with np.load("/work/pass_1.npz") as f:
    print("Pass 1 keys:", f.files)
    ys = f["source__outputs"]
with np.load("/work/pass_2.npz") as f:
    print("Pass 2 keys:", f.files)
    yt = f["answer__outputs"]

assert ys.shape == yt.shape == (1, 1025, 4)
err = np.abs(ys - yt)
print("Measured steps: 0 through 1024")
print("Maximum absolute error:", float(err.max()))
print("Exactly equal:", np.array_equal(ys, yt))
print("Mismatched scalar outputs:", int(np.count_nonzero(err)))

with np.load("/work/answer.npz") as f:
    expected_shapes = {"W": (8, 8), "b": (8,), "V": (4, 8),
                       "c": (4,), "h0": (8,)}
    assert set(f.files) == set(expected_shapes)
    for k, shape in expected_shapes.items():
        a = f[k]
        assert a.shape == shape and a.dtype == np.float64
        assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1e12
    print("Array audit passed; maximum entry magnitude:",
          max(float(np.max(np.abs(f[k]))) for k in f.files))
