# WHY: Measure weight-only clustering structure and construct initialization directions for tensor decomposition.
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.linalg import svd
D=np.load('/work/inspection.npz')
A,b,F=D['A'],D['b'],D['F']
n=np.linalg.norm(A,axis=1)
U=A/n[:,None]
gamma=np.asarray(W['bn6_gamma'])
V=F*gamma[None,:]
print("folded filter norms:", np.quantile(n,[0,.1,.5,.9,1]))
print("norm/gamma:",np.quantile(n/gamma,[0,.1,.5,.9,1]))
print("mean inter-filter cosine",((U@U.T).sum()-128)/(128*127))
ua,sa,va=svd(U,full_matrices=False)
X=ua*sa
Y=V.T/np.linalg.norm(V.T,axis=1,keepdims=True)
best={}
for k in [6,8,10,12,16,24]:
    Z=np.concatenate([X,Y],axis=1)/np.sqrt(2)
    candidates=[]
    for seed in range(20):
        centers,lab=kmeans2(Z,k,iter=60,minit='++',seed=seed)
        loss=np.sum((Z-centers[lab])**2)
        candidates.append((loss,seed,lab))
    loss,seed,lab=min(candidates,key=lambda t:t[0])
    B=np.stack([X[lab==j].mean(axis=0) for j in range(k)])
    B/=np.linalg.norm(B,axis=1,keepdims=True)
    Q=np.stack([V[:,lab==j].sum(axis=1) for j in range(k)],axis=1)
    print("k",k,"joint distortion",loss,"sizes",np.bincount(lab,minlength=k),
          "incoming cos",np.round(np.sum(X*B[lab],axis=1).mean(),4))
    if k==12:
        best=dict(X=X,U=U,V=V,va=va,B=B,Q=Q,lab=lab,gamma=gamma,n=n)
        print("12 groups", [np.where(lab==j)[0].tolist() for j in range(k)])
np.savez('/work/tensor_init.npz',**best)
