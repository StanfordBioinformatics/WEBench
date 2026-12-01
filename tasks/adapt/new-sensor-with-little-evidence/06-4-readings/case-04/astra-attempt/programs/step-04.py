# WHY: Measure alignment of learned input weights with source covariance directions, without computing activations.
import numpy as np
s=np.load("/work/source.npz")
e=np.load("/work/evidence.npz")
C=e["C"]; P=s["P"]; B=s["W1"]@P
ev,V=np.linalg.eigh(C)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("C eigenvalues",ev)
print("W1 energy along whitened covariance eigenvectors",np.sum((s["W1"]@V)**2,axis=0))
print("raw-coordinate first-layer singular values",np.linalg.svd(B,compute_uv=False))
for p in e["planes"].astype(int):
    vals,vs=np.linalg.eigh(C[np.ix_(p,p)])
    D=np.zeros((12,2)); D[p]=vs
    print("pair",p,"raw weight energy",np.sum((B@D)**2,axis=0),"variance-weighted",np.sum((B@D)**2,axis=0)*vals)
print("W1 Gram eigenvalues",np.linalg.eigvalsh(s["W1"].T@s["W1"]))
print("W2 column norms",np.linalg.norm(s["W2"],axis=0))
print("W3 centered singular values",np.linalg.svd(s["W3"]-s["W3"].mean(0),compute_uv=False))
