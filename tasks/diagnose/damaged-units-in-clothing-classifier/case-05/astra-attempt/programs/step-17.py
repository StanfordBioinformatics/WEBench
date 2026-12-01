# WHY: Construct outgoing descriptors from kernels of W3 weight vectors, and assess them against intact W1 rows.
import numpy as np
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C=C-C.mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
F=C.T; F=F/(np.linalg.norm(F,axis=1,keepdims=True)+1e-12)
K=F@F.T; H=np.eye(64)-np.ones((64,64))/64
kernels={'linear':K,'square':K*K,'cube':K**3,'positive':np.maximum(K,0)}
theta=np.arccos(np.clip(K,-1,1))
kernels['relu']=(np.sin(theta)+(np.pi-theta)*K)/np.pi
for t in [.5,1,2,4,8]:
    kernels[f'rbf{t}']=np.exp(t*(K-1))
features={}
for kn,Q in kernels.items():
    d,u=np.linalg.eigh(H@Q@H); d=np.maximum(d,0)
    for lam in [.03,.3,3,30]:
        P=(u*(d/(d+lam)))@u.T
        X=(P@B).T
        X=X/(np.sqrt(np.mean(X*X))+1e-12)
        features[f'{kn}_{lam}']=X
R1=gaussian_filter(A.reshape(12,28,28),(0,1,1)).reshape(12,-1)
R3=gaussian_filter(A.reshape(12,28,28),(0,3,3))
R3=((R3+R3[:,:,::-1])/2).reshape(12,-1)
targets={'raw':A,'smooth':R1,'broad':R3}
def coef(X,tr,te,lam,inter):
    mean=X[tr].mean(0) if inter else 0
    Z=X[tr]-mean
    q=(X[te]-mean)@Z.T@np.linalg.inv(Z@Z.T+lam*np.eye(len(tr)))
    if inter: q+=(1-q.sum(-1,keepdims=True))/len(tr)
    return q
for rn,R in targets.items():
    base=np.mean([(R[j]-R[G[G!=j]].mean(0))**2 for j in G])
    results=[]
    for kn,X in features.items():
        for inter in [False,True]:
            for lam in [1,3,10,30,100,300]:
                P=np.stack([coef(X,G[G!=j],j,lam,inter)@R[G[G!=j]] for j in G])
                results.append((np.mean((P-R[G])**2)/base,kn,lam,inter))
    results.sort()
    print(rn,'best',results[:12])
np.savez('/work/kernel_features.npz',**features)
