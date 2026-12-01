# WHY: Write the fixed, weight-only semantic/color-transfer design in the required submission schema.
import numpy as np

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
color_coef = np.load("/work/color_logit_transfer.npz")["coefficients"]

# Direct analogy: spotted cat, with a partial warm-coat substitution.
semantic = np.zeros(20, dtype=np.float64)
semantic[3] = 0.75
semantic[0] = 0.55
semantic[7] = -0.30

# Color-focused analogy, retaining one quarter of the full breed contrast.
color_base = 0.75 * color_coef
color_base[3] += 1.0
color_base[0] += 0.25
color_base[7] -= 0.25

# Shrink the color-focused direction toward the common source row.
color_transfer = 0.85 * color_base + 0.15 / 20.0
coefficients = 0.5 * semantic + 0.5 * color_transfer
coefficients += (1.0 - coefficients.sum()) / 20.0

new_fc2_w = np.empty((21, 128), dtype=np.float64)
new_fc2_b = np.empty(21, dtype=np.float64)
new_fc2_w[:20] = A
new_fc2_b[:20] = b
new_fc2_w[20] = coefficients @ A
new_fc2_b[20] = coefficients @ b + np.log(4.0)

assert np.array_equal(new_fc2_w[:20], A)
assert np.array_equal(new_fc2_b[:20], b)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w)) <= 1e6
assert np.max(np.abs(new_fc2_b)) <= 1e6

np.savez("/work/answer.npz",
         new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
np.savez("/work/design_record.npz",
         logit_coefficients=coefficients,
         novelty_bias=np.array(np.log(4.0)))

print("Bengal source-logit coefficients:", np.round(coefficients, 6))
print("Coefficient sum:", coefficients.sum())
print("Centered Bengal row norm:",
      np.linalg.norm(new_fc2_w[20] - A.mean(axis=0)))
print("Bengal bias:", new_fc2_b[20])
print("Original 20 affine classifiers preserved exactly.")
print("Saved /work/answer.npz")
