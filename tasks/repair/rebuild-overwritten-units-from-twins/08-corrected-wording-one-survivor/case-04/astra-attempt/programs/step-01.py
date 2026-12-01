# WHY: Inspect only the supplied weights and permutation generators to plan an exact orbit-based repair.
import numpy as np
from pathlib import Path
print("W keys:", list(W.keys()))
np.set_printoptions(linewidth=200, precision=8, suppress=True)
for name in ("W2", "b2", "num_damaged", "gens"):
    print(name, np.asarray(W[name]))
A = np.asarray(W["W1"])
b = np.asarray(W["b1"])
v = np.asarray(W["W2"])[0]
print("Unit, output weight, scale-free bias, scale-free row")
for i in range(len(b)):
    print(i, v[i], abs(v[i])*b[i], abs(v[i])*A[i])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
