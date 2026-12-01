# WHY: Apply the stated exact singleton-correction construction using EXECUTE measurements; no fitting or network evaluation.
import numpy as np

s = np.load("/work/supplied.npz")
x = np.load("/work/domain.npy")
measured = np.load("/work/pass_1.npz")["source__outputs"]
edits = s["edit_inputs"]
targets = s["edit_targets"]

indices = np.array([
    np.flatnonzero(np.all(x == e, axis=1)).item()
    for e in edits
])
corrections = targets - measured[indices]

W1 = np.concatenate([s["source_W1"], (2.0 * edits - 1.0).T], axis=1)
b1 = np.concatenate([s["source_b1"], 1.0 - edits.sum(axis=1)])
Wo = np.concatenate([s["source_Wo"], corrections], axis=0)
bo = s["source_bo"].copy()

np.savez("/work/answer.npz",
         W1=W1.astype(np.float64),
         b1=b1.astype(np.float64),
         Wo=Wo.astype(np.float64),
         bo=bo.astype(np.float64))

expected = measured.copy()
expected[indices] = targets
np.save("/work/expected.npy", expected)

print("Edit row indices:", indices)
print("Corrections:", corrections.ravel())
print("Saved shapes:", W1.shape, b1.shape, Wo.shape, bo.shape)
