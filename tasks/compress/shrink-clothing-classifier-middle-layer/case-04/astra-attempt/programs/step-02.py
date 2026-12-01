# WHY: Examine weight geometry and path products to design a low-rank objective.
import numpy as np
from scipy.linalg import eigh
w = np.load("/work/source_weights.npz")
W1, W2, W3 = [w[k] for k in ("W1","W2","W3")]
C3 = W3 - W3.mean(axis=0, keepdims=True)
u,s,vt = np.linalg.svd(W2, full_matrices=False)
print("W2 singular vectors: outgoing and incoming path strengths")
for i in range(16):
    print(i, round(s[i],3), round(np.linalg.norm(C3 @ u[:,i]),3),
          round(np.linalg.norm(vt[i] @ W1),3))
for name, m in [("W3 W2", C3@W2),
                ("W2 W1", W2@W1),
                ("W3 W2 W1", C3@W2@W1)]:
    sv = np.linalg.svd(m, compute_uv=False)
    print(name, "singular values", np.round(sv[:16],4))
    print("rank6 energy", (sv[:6]**2).sum()/(sv**2).sum())
r1=np.linalg.norm(W1, axis=1)
r2=np.linalg.norm(W2, axis=1)
r3=np.linalg.norm(C3, axis=0)
print("Row norms W1", np.round(np.quantile(r1,[0,.1,.25,.5,.75,.9,1]),4))
print("Row sums W1", np.round(np.quantile(W1.sum(axis=1),[0,.1,.25,.5,.75,.9,1]),4))
print("Row sums W2", np.round(np.quantile(W2.sum(axis=1),[0,.1,.25,.5,.75,.9,1]),4))
print("W1 positive fraction", np.mean(W1>0))
print("W2 positive fraction", np.mean(W2>0))
print("Centered W3 row inner products\n", np.round(C3@C3.T,3))
print("Norm b2 divided by W2 row norms",np.linalg.norm(w["b2"]/r2))
# Spatial roughness of first-layer weight images, not input images.
f=W1.reshape(128,28,28)
print("W1 spatial correlation: horizontal, vertical",
      np.sum(f[:,:,:-1]*f[:,:,1:])/np.sum(f[:,:,:-1]**2),
      np.sum(f[:,:-1,:]*f[:,1:,:])/np.sum(f[:,:-1,:]**2))
