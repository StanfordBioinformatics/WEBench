# WHY: Inspect the supplied arrays and solve the linear population-mean equations.
import numpy as np
print("Arrays:", list(W.keys()))
for name in W:
    a = W[name]
    print(name, a.shape, "range", float(np.min(a)), float(np.max(a)))
A = np.asarray(W["W1"])
mu, _, rank, sv = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
print("W1 rank:", rank, "singular values:", sv)
print("Recovered mu:", mu)
print("Mean-equation max residual:", np.max(np.abs(A @ mu + W["b1"] - W["m1"])))
print("g1:", W["g1"])
print("be1:", W["be1"])
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
np.save("/work/mu.npy", mu)
