# WHY: Measure weight-only predictability and derive candidate reconstruction coefficients for the working fault set.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C=C-C.mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
u,s,v=np.linalg.svd(C,full_matrices=False)
features={}
for p in [-1,0,1]:
    for gate in [0,1,4]:
        q=ndtr(gate*B.sum(1)/np.linalg.norm(B,axis=1))
        X=(np.diag(s[:9]**p)@v[:9]@(q[:,None]*B)).T
        features[f'p{p}g{gate}']=X/np.sqrt(np.mean(X**2))
Rs={'raw':A}
for sig in [1,2,3]:
    R=gaussian_filter(A.reshape(12,28,28),(0,sig,sig))
    Rs[f's{sig}']=R.reshape(12,-1)
    Rs[f'sym{sig}']=((R+R[:,:,::-1])/2).reshape(12,-1)
def coeff(X,tr,te,lam,intercept=True):
    m=X[tr].mean(0) if intercept else 0
    Z=X[tr]-m
    q=(X[te]-m)@Z.T@np.linalg.inv(Z@Z.T+lam*np.eye(len(tr)))
    if intercept: q+=(1-q.sum(-1,keepdims=True))/len(tr)
    return q
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for rn,R in Rs.items():
    best=[]
    baseline=np.mean([np.mean((R[j]-R[G[G!=j]].mean(0))**2) for j in G])
    for fn,X in features.items():
        for intercept in [False,True]:
            for lam in [.01,.1,.3,1,3,10,30,100]:
                pred=np.stack([coeff(X,G[G!=j],j,lam,intercept)@R[G[G!=j]] for j in G])
                mse=np.mean((pred-R[G])**2)
                best.append((mse/baseline,fn,lam,intercept))
    best.sort()
    print(rn,'best normalized MSEs',best[:5])
for fn in ['p0g0','p0g4','p1g0']:
    X=features[fn]
    for lam in [1,3,10]:
        Q=coeff(X,G,J,lam,True)
        pred=Q@A[G]
        print(fn,'lambda',lam,'coefficients, healthy order',G,'\n',Q)
        print('predicted norms',np.linalg.norm(pred,axis=1),'means',pred.mean(1))
np.savez('/work/reconstruction_features.npz',**features)
