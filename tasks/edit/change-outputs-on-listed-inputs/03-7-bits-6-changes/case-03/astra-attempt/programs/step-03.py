# WHY: Construct exact vertex-local edits algebraically, preserving all source units; prepare inputs without evaluating any network.
import itertools
import numpy as np

spec = np.load("/work/edit_spec.npz")
x, targets = spec["inputs"], spec["targets"]
measurements = np.load("/work/pass_1.npz")
source_outputs = measurements["source__outputs"]
corrections = targets - source_outputs

W1 = np.concatenate((W["source_W1"], (2.0*x - 1.0).T), axis=1).astype(np.float64)
b1 = np.concatenate((W["source_b1"], 1.0 - x.sum(axis=1))).astype(np.float64)
Wo = np.concatenate((W["source_Wo"], corrections), axis=0).astype(np.float64)
bo = np.array(W["source_bo"], dtype=np.float64, copy=True)
assert W1.shape == (7, 14) and b1.shape == (14,)
assert Wo.shape == (14, 1) and bo.shape == (1,)
np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo)

domain = np.array(list(itertools.product([0.0, 1.0], repeat=7)), dtype=np.float64)
np.save("/work/domain.npy", domain)
for i in range(16):
    np.save(f"/work/batch_{i:02d}.npy", domain[8*i:8*(i+1)])
print("Corrections:", corrections.ravel().tolist())
print("Wrote /work/answer.npz and 16 batches covering all 128 Boolean inputs.")
