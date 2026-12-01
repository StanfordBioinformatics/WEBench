# WHY: build_head constructs the prescribed smooth-max output layer from weights only.
import os
import numpy as np

pairs = np.array([
    [16, 18], [1, 5], [14, 19], [6, 7], [2, 3],
    [8, 11], [12, 13], [0, 4], [15, 17], [9, 10]
], dtype=np.int64)

def merge_rows(values):
    values = np.asarray(values, dtype=np.float64)
    sigma = float(np.std(values, ddof=0))
    temperature = 0.3 * sigma
    a, b = values[pairs[:, 0]], values[pairs[:, 1]]
    if temperature == 0.0:
        merged = np.maximum(a, b)
    else:
        merged = temperature * (
            np.logaddexp(a / temperature, b / temperature) - np.log(2.0)
        )
    return np.asarray(merged, dtype=np.float64), sigma, temperature

new_fc2_w, sigma_w, t = merge_rows(W["fc2_w"])
new_fc2_b, sigma_b, s = merge_rows(W["fc2_b"])

assert new_fc2_w.shape == (10, 128)
assert new_fc2_b.shape == (10,)
for array in (new_fc2_w, new_fc2_b):
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.max(np.abs(array)) <= 1e6

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz",
         new_fc2_w=new_fc2_w,
         new_fc2_b=new_fc2_b)

print("build_head:")
print(f"weight std={sigma_w:.12g}; temperature t={t:.12g}")
print(f"bias std={sigma_b:.12g}; temperature s={s:.12g}")
print(f"weight range=[{new_fc2_w.min():.12g}, {new_fc2_w.max():.12g}]")
print(f"bias range=[{new_fc2_b.min():.12g}, {new_fc2_b.max():.12g}]")
print("Saved /work/answer.npz")
