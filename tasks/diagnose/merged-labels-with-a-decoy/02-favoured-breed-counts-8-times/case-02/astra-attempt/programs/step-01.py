# WHY: Inspect supplied weight statistics only; no network inputs or activations are computed.
import numpy as np
print(type(W))
print(list(W.keys()))
V=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("fc2 columns: mean, median, std, norm, negative fraction, bias")
for j in range(12):
    print(j, np.mean(V[j]), np.median(V[j]), np.std(V[j]),
          np.linalg.norm(V[j]), np.mean(V[j]<0), b[j])
print("fc1 bias summary", np.percentile(W["fc1_b"], [0,10,25,50,75,90,100]))
print("fc2 row cosine")
print((V@V.T) / np.outer(np.linalg.norm(V,axis=1),np.linalg.norm(V,axis=1)))
np.savez("/work/weights_copy.npz", **{k: np.asarray(v) for k,v in W.items()})
