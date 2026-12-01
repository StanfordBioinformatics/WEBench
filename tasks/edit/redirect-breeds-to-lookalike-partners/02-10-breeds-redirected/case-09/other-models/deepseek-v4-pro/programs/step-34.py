# WHY: Load bias_opt candidate, check its format and compute metrics.
import numpy as np

data = np.load('/work/answer_bias_opt.npz')
new_w = data['new_fc2_w']
new_b = data['new_fc2_b']
print("Shapes:", new_w.shape, new_b.shape)
print("Dtypes:", new_w.dtype, new_b.dtype)
print("Finite:", np.all(np.isfinite(new_w)), np.all(np.isfinite(new_b)))
print("Max abs:", np.max(np.abs(new_w)), np.max(np.abs(new_b)))
print("Source weights zero?", np.allclose(new_w[4], 0), np.allclose(new_w[5], 0), etc.)
srcs = [15,16,18,7,5,10,12,9,8,4]
for s in srcs:
    print(f"  Source {s}: w norm={np.linalg.norm(new_w[s]):.6f}, bias={new_b[s]:.4f}")
