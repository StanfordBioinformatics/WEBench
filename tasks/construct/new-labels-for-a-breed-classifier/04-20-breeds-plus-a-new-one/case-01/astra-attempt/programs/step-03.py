# WHY: Build the output layer from supplied weights alone, using related-breed interpolation and a fixed prior offset.
import numpy as np
import json
from pathlib import Path

Path("/work").mkdir(parents=True, exist_ok=True)
V = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
mean_w = V.mean(axis=0)
mean_b = float(b.mean())
C = V - mean_w

alpha = np.zeros(20, dtype=np.float64)
alpha[7] = 0.45   # American Pit Bull Terrier: muscular, short-coated dog
alpha[6] = 0.30   # American Bulldog: broad head and short muzzle
alpha[17] = 0.25  # Pug: short muzzle and dark facial mask

direction = alpha @ C
target_norm = float(np.median(np.linalg.norm(C, axis=1)))
gain = target_norm / float(np.linalg.norm(direction))
prior_offset = float(np.log(4.0))

new_fc2_w = np.empty((21, 128), dtype=np.float64)
new_fc2_b = np.empty(21, dtype=np.float64)
new_fc2_w[:20] = V
new_fc2_b[:20] = b
new_fc2_w[20] = mean_w + gain * direction
new_fc2_b[20] = mean_b + gain * float(alpha @ (b - mean_b)) + prior_offset

assert np.array_equal(new_fc2_w[:20], V)
assert np.array_equal(new_fc2_b[:20], b)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max()) <= 1e6

np.savez("/work/answer.npz",
         new_fc2_w=new_fc2_w,
         new_fc2_b=new_fc2_b)

print("BUILD_HEAD")
print("Interpolation weights:", {int(i): float(alpha[i]) for i in np.flatnonzero(alpha)})
print("Centered direction norm:", float(np.linalg.norm(direction)))
print("Target centered norm:", target_norm)
print("Gain:", gain)
print("Fixed prior offset:", prior_offset)
print("Boxer bias:", float(new_fc2_b[20]))
print("Boxer weight range:", (float(new_fc2_w[20].min()), float(new_fc2_w[20].max())))
print("Original 20 affine rows copied exactly.")
print("Written /work/answer.npz")
