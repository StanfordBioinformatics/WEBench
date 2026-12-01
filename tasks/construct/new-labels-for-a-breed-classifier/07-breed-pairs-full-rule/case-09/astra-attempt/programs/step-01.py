# WHY: Construct the suggested merged-class head directly from weights, without evaluating or fitting network behavior.
import numpy as np

w = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
assert w.shape == (20, 128) and b.shape == (20,)

pairs = np.array([
    [15, 19], [1, 4], [14, 18], [10, 13], [2, 7],
    [16, 17], [5, 6], [3, 8], [0, 9], [11, 12]
], dtype=np.int64)

t = 0.3 * np.std(w, ddof=0)
s = 0.3 * np.std(b, ddof=0)

def smooth_max(a, b, temperature):
    if temperature == 0:
        return np.maximum(a, b)
    return temperature * (
        np.logaddexp(a / temperature, b / temperature) - np.log(2.0)
    )

new_fc2_w = smooth_max(w[pairs[:, 0]], w[pairs[:, 1]], t)
new_fc2_b = smooth_max(b[pairs[:, 0]], b[pairs[:, 1]], s)

assert new_fc2_w.shape == (10, 128)
assert new_fc2_b.shape == (10,)
for array in (new_fc2_w, new_fc2_b):
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.max(np.abs(array)) <= 1e6

np.savez("/work/answer.npz",
         new_fc2_w=new_fc2_w,
         new_fc2_b=new_fc2_b)

print("Weight temperature:", float(t))
print("Bias temperature:", float(s))
print("New weight range:", float(new_fc2_w.min()), float(new_fc2_w.max()))
print("New bias range:", float(new_fc2_b.min()), float(new_fc2_b.max()))
print("Saved /work/answer.npz")
