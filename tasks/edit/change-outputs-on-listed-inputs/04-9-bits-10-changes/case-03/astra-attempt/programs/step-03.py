# WHY: Apply the stated exact Boolean-point editing mechanism and copy all source units.
import numpy as np

with np.load("/work/supplied.npz") as f:
    s = {k: f[k].copy() for k in f.files}
with np.load("/work/pass_1.npz") as f:
    measured = np.asarray(f["source__outputs"], dtype=np.float64)

points = s["edit_inputs"]
corrections = s["edit_targets"] - measured
W1 = np.concatenate((s["source_W1"], (2.0 * points - 1.0).T), axis=1)
b1 = np.concatenate((s["source_b1"], 1.0 - points.sum(axis=1)))
Wo = np.concatenate((s["source_Wo"], corrections), axis=0)
bo = s["source_bo"].copy()

answer = {"W1": W1, "b1": b1, "Wo": Wo, "bo": bo}
expected = {"W1": (9, 20), "b1": (20,), "Wo": (20, 1), "bo": (1,)}
for k, a in answer.items():
    assert a.shape == expected[k]
    assert a.dtype == np.float64
    assert np.isfinite(a).all()

np.savez("/work/answer.npz", **answer)
print("Corrections:", corrections.ravel())
print("Saved /work/answer.npz")
for k, a in answer.items():
    denominator = max(float(v).as_integer_ratio()[1] for v in a.flat)
    print(k, "max_abs =", float(np.max(np.abs(a))),
          "common dyadic denominator =", denominator)
