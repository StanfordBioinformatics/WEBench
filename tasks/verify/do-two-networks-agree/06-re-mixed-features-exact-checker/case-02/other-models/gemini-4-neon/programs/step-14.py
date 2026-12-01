# WHY: Inspect Pass 1 and Pass 2 saved results, verify candidate 2's float64 coordinates and bounds, and write /work/answer.npz.
import numpy as np
from fractions import Fraction

p1 = np.load("/work/pass_1.npz")
p2 = np.load("/work/pass_2.npz")
c2 = np.load("/work/cand_x2.npy")

print("Pass 1 diffs (y_A - y_B):", (p1["net_a__outputs"] - p1["net_b__outputs"]).ravel())
diffs2 = (p2["net_a__outputs"] - p2["net_b__outputs"]).ravel()
print("Pass 2 diffs (y_A - y_B):", diffs2)
for i, d in enumerate(diffs2):
    print(f"  cand2[{i}]: y_A={p2['net_a__outputs'][i,0]:.15f}, y_B={p2['net_b__outputs'][i,0]:.15f}, diff={d:+.15f}, |diff|={abs(d):.15f}")

best_idx = int(np.argmax(np.abs(diffs2)))
x_best = c2[best_idx].astype(np.float64)
print(f"\nSelected best candidate index={best_idx}, |y_A - y_B|={abs(diffs2[best_idx]):.15f}")
print("x_best:", repr(x_best))
print("min(x_best):", x_best.min(), "max(x_best):", x_best.max(), "all_finite:", np.all(np.isfinite(x_best)))
denom_bits = [Fraction(float(v)).denominator.bit_length() - 1 for v in x_best]
print("x_best dyadic denominator bits:", denom_bits, "max:", max(denom_bits))

assert x_best.shape == (16,)
assert x_best.dtype == np.float64
assert np.all(np.isfinite(x_best))
assert np.all(x_best >= -1.0) and np.all(x_best <= 1.0)

answer = {
    "verdict": np.array([0.0], dtype=np.float64),
    "x": x_best,
    "a_kind": np.zeros((3, 256), dtype=np.float64),
    "a_group": np.zeros((3, 256), dtype=np.float64),
    "a_scale": np.ones((3, 256), dtype=np.float64),
    "b_kind": np.zeros((3, 256), dtype=np.float64),
    "b_group": np.zeros((3, 256), dtype=np.float64),
    "b_scale": np.ones((3, 256), dtype=np.float64),
}
np.savez("/work/answer.npz", **answer)

# Reload and verify contents
chk = np.load("/work/answer.npz")
print("\nSaved /work/answer.npz keys:", sorted(chk.files))
for k in sorted(chk.files):
    a = chk[k]
    print(f"  {k:8s}: shape={a.shape}, dtype={a.dtype}, min={a.min()}, max={a.max()}")
