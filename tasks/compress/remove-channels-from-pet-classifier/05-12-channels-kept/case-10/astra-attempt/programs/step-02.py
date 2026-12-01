# WHY: Measure channel alignment and weight-derived odd/even coefficient structure, without evaluating any network.
import numpy as np
D=np.load("/work/folded.npz"); A=D["A"]; b=D["b"]; F=D["F"]
S=np.load("/work/source_weights.npz")
U=A/np.linalg.norm(A,axis=1,keepdims=True)
V=F/np.linalg.norm(F,axis=0,keepdims=True)
G=U@U.T
H=V.T@V
mask=~np.eye(128,dtype=bool)
print("kernel offdiagonal cosine quantiles",np.quantile(G[mask],[0,.01,.05,.25,.5,.75,.95,.99,1]))
Gp=G.copy(); np.fill_diagonal(Gp,-2)
Gn=G.copy(); np.fill_diagonal(Gn,2)
print("nearest positive cosines",np.quantile(Gp.max(1),[0,.1,.25,.5,.75,.9,1]))
print("nearest negative cosines",np.quantile(Gn.min(1),[0,.1,.25,.5,.75,.9,1]))
print("correlation of incoming/outgoing cosines",np.corrcoef(G[mask],H[mask]))
print("fc1 column sums/norm",np.linalg.norm(F.sum(1)), np.linalg.norm(F))
print("fc1 row sums min/max",F.sum(1).min(),F.sum(1).max())
print("fc2 singular values",np.linalg.svd(S["fc2_w"],compute_uv=False))
print("channel cosine top pairs")
idx=np.argsort(Gp.ravel())[-16:][::-1]
for z in idx[::2]:
    i,j=np.unravel_index(z,Gp.shape)
    print(i,j,"in",G[i,j],"out",H[i,j])
print("negative pairs")
idx=np.argsort(Gn.ravel())[:16]
for z in idx[::2]:
    i,j=np.unravel_index(z,Gn.shape)
    print(i,j,"in",G[i,j],"out",H[i,j])
for degree in [1,2,3,4]:
    K=G**degree
    T=F@K@F.T
    ev=np.linalg.eigvalsh((T+T.T)/2)[::-1]
    print("homogeneous tensor degree",degree,"norm",np.sqrt(np.trace(T)),
          "eigenvalues",np.round(ev[:16],4),
          "12-tail fraction",sum(ev[12:])/sum(ev))
for l in range(1,7):
    gm=S[f"bn{l}_gamma"]; bt=S[f"bn{l}_beta"]; vr=S[f"bn{l}_var"]
    print("BN",l,"gamma",np.quantile(gm,[0,.5,1]),"beta",np.quantile(bt,[0,.5,1]),
          "var",np.quantile(vr,[0,.5,1]))
