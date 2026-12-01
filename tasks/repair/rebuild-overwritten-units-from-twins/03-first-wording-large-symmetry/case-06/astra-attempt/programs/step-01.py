# WHY: Inspect the supplied weight tensors and permutation generators to find algebraic structure.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype)
print("permutations:")
for g in W["gens"]:
    print(np.argmax(g, axis=1))
print("b2", W["b2"], "num_damaged", W["num_damaged"])
for i, (w,b,c) in enumerate(zip(W["W1"],W["b1"],W["W2"].reshape(-1))):
    print(i, "c",c,"b",b,"w",w.tolist())
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
