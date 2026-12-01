# WHY: Compare adjacent-layer weight Gram matrices and their shared subspaces; no activations are computed.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
fb=np.asarray(W["conv6_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("conv6 bias and filter norms summary")
print(np.quantile(fb,[0,.1,.25,.5,.75,.9,1]))
print(np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
G=F@F.T
K=U.T@U
mask=~np.eye(128,dtype=bool)
Gc=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
Kc=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
print("offdiag Gram correlations raw, normalized",np.corrcoef(G[mask],K[mask])[0,1],np.corrcoef(Gc[mask],Kc[mask])[0,1])
evals,B=np.linalg.eigh(Gc)
B=B[:,::-1]
print("conv6 normalized Gram eigenvalues",evals[::-1][:20])
print("conv6 eigenvectors overlap constant",B[:,:20].T@np.ones(128)/np.sqrt(128))
# Remove directions prominent in the frozen trunk's filter Gram matrix from the constant direction.
for n in [0,1,2,4,8,12,16,24,32,48,64,80]:
    d=np.ones(128)
    d-=B[:,:n]@(B[:,:n].T@d)
    d/=np.linalg.norm(d)
    y=U@d
    X=np.c_[np.ones(128),V.T]
    co=np.linalg.lstsq(X,y,rcond=None)[0]
    print("removed",n,"alignment coef",co[1:],"rowcorr",np.array([np.corrcoef(y,v)[0,1] for v in V]))
# Other weight-derived channel-scale directions, normalized to comparable size.
for name,d in [("filter norm",np.linalg.norm(F,axis=1)),("abs bias",abs(fb)),
               ("filter norm inverse",1/np.linalg.norm(F,axis=1))]:
    d=d/np.linalg.norm(d)
    co=np.linalg.lstsq(np.c_[np.ones(128),V.T],U@d,rcond=None)[0]
    print(name,co[1:])
