# WHY: Apply the stated analytic vertex-overwrite construction, without fitting or search.
import numpy as np
from itertools import product

a = np.load("/work/provided.npz")
e = a["edit_inputs"]
t = a["edit_targets"]
measured = np.load("/work/pass_1.npz")["source__outputs"]

assert np.all((e == 0) | (e == 1))
assert np.unique(e, axis=0).shape[0] == 3

W1 = np.concatenate([a["source_W1"], (2.0 * e - 1.0).T], axis=1)
b1 = np.concatenate([a["source_b1"], 1.0 - e.sum(axis=1)])
Wo = np.concatenate([a["source_Wo"], t - measured], axis=0)
bo = a["source_bo"].copy()

np.savez("/work/answer.npz",
         W1=W1.astype(np.float64),
         b1=b1.astype(np.float64),
         Wo=Wo.astype(np.float64),
         bo=bo.astype(np.float64))

domain = np.array(list(product([0.0, 1.0], repeat=5)), dtype=np.float64)
np.save("/work/domain.npy", domain)
for i in range(4):
    np.save(f"/work/domain_batch_{i}.npy", domain[8*i:8*(i+1)])

print("Overwrite coefficients:", (t - measured).ravel())
print("Saved tensor shapes:", W1.shape, b1.shape, Wo.shape, bo.shape)
print("Prepared all 32 Boolean inputs in four batches.")
