# WHY: Inspect the supplied arrays and output-weight relationships; no network is run.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
F = np.asarray(W["fc2_w"])
C = np.corrcoef(F)
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("Output weight correlations:\n", C)
print("Output biases:", W["fc2_b"])
print("Listed breed public indices:", np.argmax(W["names_onehot"],axis=1))
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
