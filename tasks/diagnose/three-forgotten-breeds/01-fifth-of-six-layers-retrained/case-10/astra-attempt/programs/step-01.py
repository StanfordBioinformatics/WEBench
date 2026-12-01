# WHY: Inspect supplied weight tensors and basic statistics without computing network activations.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W), list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", round(float(a.mean()),6), "std", round(float(a.std()),6),
          "min/max", np.round([a.min(),a.max()],5))
np.savez('/work/weights.npz', **{k: np.asarray(W[k]) for k in W})
