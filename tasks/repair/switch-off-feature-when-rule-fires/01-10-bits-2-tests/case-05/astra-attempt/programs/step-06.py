# WHY: Analyze only recorded EXECUTE results and verify a weight-based integer lattice certificate.
import numpy as np

src = np.load("/work/pass_1.npz")
cand = np.load("/work/pass_2.npz")
P = np.asarray(W["predicate_weights"])
thresholds = np.asarray(W["thresholds"])
s = int(np.argmax(W["selector"]))

# Task-defined correction using source activations returned by EXECUTE.
scores = src["source__hidden1"] @ P
bits = scores >= thresholds
intervene = np.logical_xor(bits[:, 0], bits[:, 1])
removed = intervene * src["source__hidden2"][:, s]
expected = src["source__outputs"] - removed[:, None] * np.asarray(W["source_head"])[s]
observed = cand["answer__outputs"]
err = float(np.max(np.abs(observed - expected)))
print("Passes 1–2 diagnostic maximum absolute error:", err)
print("Predicate pattern counts [00, 01, 10, 11]:",
      np.bincount(2*bits[:, 0].astype(int) + bits[:, 1].astype(int), minlength=4))
print("Intervention inputs:", int(intervene.sum()))
print("Inputs with nonzero selected-feature removal:", int(np.count_nonzero(removed)))
assert err == 0.0

# A Boolean affine sum, and its ReLU, lie on the column's coefficient lattice.
coeff = np.vstack([W["source_W1"], W["source_b1"]])
scaled = 2 * coeff
assert np.array_equal(scaled, np.rint(scaled))
lattice = np.gcd.reduce(np.abs(scaled.astype(np.int64)), axis=0) / 2
contributions = lattice[:, None] * P
assert np.array_equal(contributions, np.rint(contributions))
assert np.array_equal(thresholds, np.rint(thresholds))
print("Hidden1 coefficient lattice:", lattice)
print("Integer predicate scores and integer thresholds certified from weights.")
print("Candidate unchanged.")
