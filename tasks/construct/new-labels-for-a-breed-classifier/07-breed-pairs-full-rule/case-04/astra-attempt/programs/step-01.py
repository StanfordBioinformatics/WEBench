# WHY: Weight-only construction of the stated smooth-max merged output layer.
import os
import numpy as np

w = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
assert w.shape == (20, 128) and b.shape == (20,)

pairs = np.array([
    [8, 9], [4, 5], [3, 7], [0, 1], [11, 12],
    [15, 16], [2, 6], [10, 13], [14, 19], [17, 18]
], dtype=np.int64)

weight_std = np.std(w, ddof=0)
bias_std = np.std(b, ddof=0)
t = 0.3 * weight_std
s = 0.3 * bias_std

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
    assert np.all(np.isfinite(array))
    assert np.max(np.abs(array)) <= 1e6

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz",
         new_fc2_w=new_fc2_w,
         new_fc2_b=new_fc2_b)

print("Weight-only construction:")
print("weight_std =", weight_std, "; temperature t =", t)
print("bias_std =", bias_std, "; temperature s =", s)
print("Saved /work/answer.npz")
print("Shapes:", new_fc2_w.shape, new_fc2_b.shape)
print("Maximum absolute entries:",
      np.max(np.abs(new_fc2_w)), np.max(np.abs(new_fc2_b)))
