# WHY: Apply the stated Boolean-point correction formula, without optimization or network evaluation.
import numpy as np

d = np.load("/work/edit_data.npz")
m = np.load("/work/pass_1.npz")
a = d["edit_inputs"]
source_at_edits = m["source__outputs"]
corrections = d["edit_targets"] - source_at_edits

W1 = np.concatenate([d["source_W1"], (2.0 * a - 1.0).T], axis=1)
b1 = np.concatenate([d["source_b1"], 1.0 - a.sum(axis=1)])
Wo = np.concatenate([d["source_Wo"], corrections], axis=0)
bo = d["source_bo"].copy()

assert np.array_equal(W1[:, :10], d["source_W1"])
assert np.array_equal(b1[:10], d["source_b1"])
assert np.array_equal(Wo[:10], d["source_Wo"])
assert np.array_equal(bo, d["source_bo"])

np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo)
print("Correction coefficients:", corrections.ravel().tolist())
print("Submission:", {k: v.shape for k, v in
                      dict(W1=W1, b1=b1, Wo=Wo, bo=bo).items()})
