# WHY: Measure weight-only cross-layer alignments to design a rank-6 factorization.
import numpy as np
from scipy.linalg import eigh
w=np.load("/work/source_weights.npz")
W1,W2,W3=[w[k] for k in ("W1","W2","W3")]
H=np.eye(10)-np.ones((10,10))/10
V=H@W3
def spec(name,M):
    s=np.linalg.svd(M,compute_uv=False)
    print(name, "singular values", np.round(s[:16],4),
          "rank6 energy", np.sum(s[:6]**2)/np.sum(s**2))
spec("W2 W1",W2@W1)
spec("centered W3 W2",V@W2)
spec("centered W3 W2 W1",V@W2@W1)
spec("centered W3",V)
print("W1 row norm quantiles:",np.quantile(np.linalg.norm(W1,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("W2 row norm quantiles:",np.quantile(np.linalg.norm(W2,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("W2 column norm quantiles:",np.quantile(np.linalg.norm(W2,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("W3 column norm quantiles:",np.quantile(np.linalg.norm(V,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("W2 positive fraction:",np.mean(W2>0))
print("W2 row sums quantiles:",np.quantile(np.sum(W2,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("W2 column sums quantiles:",np.quantile(np.sum(W2,axis=0),[0,.1,.25,.5,.75,.9,1]))
U,s,Vt=np.linalg.svd(W2)
for r in [6,10,20,40]:
    E=W2-(U[:,:r]*s[:r])@Vt[:r]
    print("W2 SVD rank",r,
          "relative residual W3",np.linalg.norm(V@E)/np.linalg.norm(V@W2),
          "W1",np.linalg.norm(E@W1)/np.linalg.norm(W2@W1),
          "both",np.linalg.norm(V@E@W1)/np.linalg.norm(V@W2@W1))
print("bias quantiles",[(k,np.quantile(w[k],[0,.25,.5,.75,1])) for k in ['b1','b2','b3']])
