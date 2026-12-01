# WHY: Apply the stated exact indicator construction, without fitting or running a network.
import itertools
import numpy as np

a = np.load("/work/supplied_arrays.npz")
p = np.load("/work/pass_1.npz")
v = np.asarray(a["edit_inputs"], dtype=np.float64)
t = np.asarray(a["edit_targets"], dtype=np.float64)
measured = np.asarray(p["source__outputs"], dtype=np.float64).reshape(3, 1)

assert v.shape == (3, 5)
assert np.all((v == 0) | (v == 1))
assert len(np.unique(v, axis=0)) == 3

delta = t - measured
W1 = np.concatenate((a["source_W1"], (2.0 * v - 1.0).T), axis=1)
b1 = np.concatenate((a["source_b1"], 1.0 - v.sum(axis=1)))
Wo = np.concatenate((a["source_Wo"], delta), axis=0)
bo = a["source_bo"].copy()

np.savez("/work/answer.npz",
         W1=np.asarray(W1, dtype=np.float64),
         b1=np.asarray(b1, dtype=np.float64),
         Wo=np.asarray(Wo, dtype=np.float64),
         bo=np.asarray(bo, dtype=np.float64))

domain = np.array(list(itertools.product((0.0, 1.0), repeat=5)), dtype=np.float64)
for i in range(4):
    np.save(f"/work/domain_{i}.npy", domain[8*i:8*(i+1)])

print("Correction coefficients:", delta.ravel().tolist())
print("Saved /work/answer.npz and four eight-input verification batches.")
