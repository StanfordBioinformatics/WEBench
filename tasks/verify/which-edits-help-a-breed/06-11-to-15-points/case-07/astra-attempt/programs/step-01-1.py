# WHY: Inspect output-weight edits and their target rows without evaluating the network.
import numpy as np
print("Available arrays:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
targets = [3,9,19,8,13,14,17,12,15,1]
print("fc2 shape", F.shape, "bias", np.round(b,4))
print("fc2 row norms", np.round(np.linalg.norm(F,axis=1),4))
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    rownorm = np.linalg.norm(D,axis=1)
    d = D[c] - np.mean(np.delete(D,c,axis=0),axis=0)
    v = F[c] - np.mean(np.delete(F,c,axis=0),axis=0)
    print("\nEDIT",j,"TARGET",c)
    print("row norms",np.round(rownorm,5))
    print("target min/max/mean, pos/neg", D[c].min(),D[c].max(),D[c].mean(),
          np.count_nonzero(D[c]>0),np.count_nonzero(D[c]<0))
    print("relative delta min/max/mean",d.min(),d.max(),d.mean())
    print("relative cosine/base coeff",np.dot(d,v)/(np.linalg.norm(d)*np.linalg.norm(v)),np.dot(d,v)/np.dot(v,v))
    print("delta singular values",np.round(np.linalg.svd(D,compute_uv=False)[:6],6))
