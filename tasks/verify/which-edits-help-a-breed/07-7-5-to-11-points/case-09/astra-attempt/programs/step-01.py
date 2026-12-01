# WHY: Inspect weight-only summaries to identify how each edit changes class margins.
import numpy as np
print(type(W))
print(list(W.keys()))
A = W["fc2_w"]
b = W["fc2_b"]
classes = [15,19,2,17,16,0,3,14,6,10]
print("fc2 row norms",np.round(np.linalg.norm(A,axis=1),4))
print("fc2 bias",np.round(b,4))
for j,c in enumerate(classes):
    D = W[f"edit{j}_dw"]
    M = D[c] - np.delete(D,c,axis=0)
    s = np.linalg.svd(D,compute_uv=False)
    v = D[c] - D.mean(axis=0)
    u = A[c] - A.mean(axis=0)
    print("\nEDIT",j,"class",c,"norm",np.linalg.norm(D))
    print("row norms",np.round(np.linalg.norm(D,axis=1),5))
    print("singular values",np.round(s[:8],6))
    print("target centered delta min,max,mean",v.min(),v.max(),v.mean(),
          "cos with target w",np.dot(v,u)/(np.linalg.norm(v)*np.linalg.norm(u)))
    print("margin delta min,max; positive fraction",M.min(),M.max(),(M>0).mean())
