# WHY: Inspect supplied weights and generators to formulate an exact, weight-only orbit repair.
import numpy as np
print("Arrays:", [(k, np.asarray(v).shape) for k, v in W.items()])
np.set_printoptions(linewidth=220, precision=8, suppress=True)
for k in ("W2", "b2", "num_damaged", "gens"):
    print(k, np.asarray(W[k]))
a = np.abs(W["W2"][0])
print("Scaled rows r = |W2| W1, scaled bias c = |W2| b1:")
for i in range(40):
    print(i, "out", W["W2"][0,i], "c", a[i]*W["b1"][i], "r", a[i]*W["W1"][i])
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
