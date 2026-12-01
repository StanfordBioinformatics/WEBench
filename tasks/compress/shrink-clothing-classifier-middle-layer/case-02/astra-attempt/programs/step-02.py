# WHY: Measure weight compositions and alignment, without evaluating a network on any input.
import numpy as np
z = np.load("/work/source_weights.npz")
W1,W2,W3 = (z[k].astype(np.float64) for k in ("W1","W2","W3"))
C3 = W3-W3.mean(axis=0,keepdims=True)
for name, M in [("centered W3", C3), ("W3c W2", C3@W2),
                ("W2 W1", W2@W1), ("W3c W2 W1", C3@W2@W1)]:
    s=np.linalg.svd(M,compute_uv=False)
    print(name, "spectrum", np.round(s[:20],4), "top6", (s[:6]**2).sum()/(s**2).sum())
print("W1 row norm percentiles",np.percentile(np.linalg.norm(W1,axis=1),[0,10,25,50,75,90,100]))
print("W2 row norm percentiles",np.percentile(np.linalg.norm(W2,axis=1),[0,10,25,50,75,90,100]))
print("W3c column norm percentiles",np.percentile(np.linalg.norm(C3,axis=0),[0,10,25,50,75,90,100]))
print("W1 row sums percentiles", np.percentile(W1.sum(1),[0,10,25,50,75,90,100]))
print("W2 row sums percentiles", np.percentile(W2.sum(1),[0,10,25,50,75,90,100]))
print("W3c row cosine")
G=C3@C3.T
print(np.round(G/np.sqrt(np.outer(np.diag(G),np.diag(G))),2))
u,s,vt=np.linalg.svd(W2, full_matrices=False)
print("W3c weight on first 20 W2 left singular vectors",np.round(np.linalg.norm(C3@u[:,:20],axis=0),3))
