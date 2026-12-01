# WHY: Construct exact Boolean-point edits from copied source weights and Pass 1 measurements.
import numpy as np

edits = np.asarray(W["edit_inputs"], dtype=np.float64)
targets = np.asarray(W["edit_targets"], dtype=np.float64)
with np.load("/work/pass_1.npz") as measured:
    source_at_edits = np.asarray(measured["source__outputs"], dtype=np.float64)
assert source_at_edits.shape == targets.shape == (16, 1)

W1 = np.concatenate(
    [W["source_W1"], (2.0 * edits - 1.0).T], axis=1
).astype(np.float64)
b1 = np.concatenate(
    [W["source_b1"], 1.0 - edits.sum(axis=1)]
).astype(np.float64)
Wo = np.concatenate(
    [W["source_Wo"], targets - source_at_edits], axis=0
).astype(np.float64)
bo = np.array(W["source_bo"], dtype=np.float64, copy=True)

assert W1.shape == (11, 28)
assert b1.shape == (28,)
assert Wo.shape == (28, 1)
assert bo.shape == (1,)
assert all(np.all(np.isfinite(a)) for a in (W1, b1, Wo, bo))
np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo)

print("Edit targets:", targets.ravel().tolist())
print("Detector coefficients:", Wo[12:, 0].tolist())
print("Saved /work/answer.npz")
