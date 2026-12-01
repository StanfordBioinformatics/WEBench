# WHY: Apply the stated indicator construction, without fitting or running a network.
import itertools
import numpy as np

data = np.load("/work/supplied.npz")
measurements = np.load("/work/pass_1.npz")
edits = np.asarray(data["edit_inputs"], dtype=np.float64)
corrections = data["edit_targets"] - measurements["source__outputs"]

W1 = np.concatenate([data["source_W1"], (2.0 * edits - 1.0).T], axis=1)
b1 = np.concatenate([data["source_b1"], 1.0 - edits.sum(axis=1)])
Wo = np.concatenate([data["source_Wo"], corrections], axis=0)
bo = data["source_bo"].copy()

np.savez("/work/answer.npz",
         W1=W1.astype(np.float64),
         b1=b1.astype(np.float64),
         Wo=Wo.astype(np.float64),
         bo=bo.astype(np.float64))
print("Correction coefficients:", corrections.ravel().tolist())

domain = np.array(list(itertools.product([0.0, 1.0], repeat=5)), dtype=np.float64)
for batch in range(4):
    np.save(f"/work/domain_{batch}.npy", domain[8*batch:8*(batch+1)])
print("Saved candidate and four batches covering all 32 Boolean inputs.")
