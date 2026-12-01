# WHY: Evaluate orthogonal Procrustes weight transport using held-out weight rows only.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C-=C.mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
features={}
for gate in [0,1,2,4,8]:
    p=ndtr(gate*B.sum(1)/np.linalg.norm(B,axis=1))
    u,s,v=np.linalg.svd(C@(p[:,None]*B),full_matrices=False)
    for power in [.25,.5,.75,1]:
        X=v[:9].T*(s[:9]**power)
        features[f'g{gate}p{power}']=X
def proc(X,R,tr,te,center,scale_mode):
    mx=X[tr].mean(0) if center else np.zeros(X.shape[1])
    my=R[tr].mean(0) if center else np.zeros(R.shape[1])
    Z=X[tr]-mx; Y=R[tr]-my
    U,s,VT=np.linalg.svd(Z.T@Y,full_matrices=False)
    keep=s>max(s.max()*1e-10,1e-12)
    T=U[:,keep]@VT[keep]
    scale=s.sum()/np.sum(Z*Z) if scale_mode=='fit' else np.sqrt(np.sum(Y*Y)/np.sum(Z*Z))
    pred=my+scale*(X[te]-mx)@T
    return pred
targets={'raw':A,'smooth':gaussian_filter(A.reshape(12,28,28),(0,1,1)).reshape(12,-1)}
records=[]
for rn,R in targets.items():
    base=np.mean([(R[j]-R[G[G!=j]].mean(0))**2 for j in G])
    res=[]
    for name,X in features.items():
        for center in [False,True]:
            for scale_mode in ['fit','variance']:
                P=np.stack([proc(X,R,G[G!=j],j,center,scale_mode) for j in G])
                mse=np.mean((P-R[G])**2)/base
                cosine=np.mean(np.sum(P*R[G],1)/(np.linalg.norm(P,axis=1)*np.linalg.norm(R[G],axis=1)))
                res.append((mse,-cosine,name,center,scale_mode))
    res.sort()
    print(rn,'best MSE',res[:10])
    print(rn,'best cosine',sorted(res,key=lambda z:z[1])[:10])
    records.extend([(rn,)+q for q in res])
for name in ['g0p1','g1p0.5','g4p0.5','g4p0.25']:
    for mode in ['fit','variance']:
        P=proc(features[name],A,G,J,True,mode)
        print(name,mode,'pred norms',np.linalg.norm(P,axis=1),'means',P.mean(1))
np.savez('/work/procrustes_features.npz',**features)
