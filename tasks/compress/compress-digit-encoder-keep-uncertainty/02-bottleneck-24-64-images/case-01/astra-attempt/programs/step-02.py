# WHY: Analyze weight-only compression metrics and input covariance conditioning.
import numpy as np
Z=np.load("/work/source_arrays.npz")
A=Z["W"]; M=Z["M"]; L=Z["L"]; X=Z["X_cal"]
m=X.mean(0); C0=(X-m).T@(X-m)/len(X); C=C0+np.outer(m,m)
print("M row norms",np.linalg.norm(M,axis=1))
print("L row norms",np.linalg.norm(L,axis=1))
print("D1 column norms",np.linalg.norm(Z["D1"],axis=0))
print("M column norm percentiles",np.percentile(np.linalg.norm(M,axis=0),[0,10,25,50,75,90,100]))
print("L column norm percentiles",np.percentile(np.linalg.norm(L,axis=0),[0,10,25,50,75,90,100]))
print("b percentiles",np.percentile(Z["b"],[0,10,25,50,75,90,100]))
print("L signed row sums",L.sum(1))
print("a",Z["a"],"d",Z["d"])
for name,S in [
    ("empirical",C),
    ("diagonal-shrinkage",np.outer(m,m)+.85*C0+.15*np.diag(np.diag(C0))),
    ("ridge",C+.01*np.eye(64))
]:
    e,Q=np.linalg.eigh(S); B=(Q*np.sqrt(np.maximum(e,0)))@Q.T
    sv=np.linalg.svd(A@B,compute_uv=False)
    print(name,"sv",sv[:35])
    print(name,"rank24 relative squared residual",float(np.sum(sv[24:]**2)/np.sum(sv**2)),
          "absolute squared residual",float(np.sum(sv[24:]**2)))
np.savez("/work/input_statistics.npz",mean=m,cov=C0,second=C)
