# WHY: Inspect supplied weights and the permutation generator; no network evaluation is performed.
import numpy as np
np.set_printoptions(linewidth=220, precision=6, suppress=True)
print("keys:", list(W.keys()))
A = W["W1"]; b = W["b1"]; c = W["W2"].reshape(-1)
print("generator:\n", W["gens"])
print("num_damaged:", W["num_damaged"], "b2:", W["b2"])
for i in range(len(b)):
    print(i, "out=", c[i], "bias=", b[i], "norm=", np.linalg.norm(A[i]), "row=", A[i])
np.savez("/work/given.npz", **{k: W[k] for k in W.keys()})
