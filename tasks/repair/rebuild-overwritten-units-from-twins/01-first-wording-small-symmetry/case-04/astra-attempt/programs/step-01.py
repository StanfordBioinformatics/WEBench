# WHY: Inspect the supplied weights and permutation structure to identify algebraic redundancy and damaged rows.
import numpy as np
print("W keys:", list(W.keys()))
np.set_printoptions(linewidth=220, precision=8, suppress=True)
for k in ["W1","b1","W2","b2","num_damaged"]:
    print(k, np.asarray(W[k]))
for k,g in enumerate(W["gens"]):
    print("generator",k,"row-to-column permutation",np.argmax(g,axis=1))
np.savez("/work/given.npz", **{k:np.asarray(v) for k,v in W.items()})
