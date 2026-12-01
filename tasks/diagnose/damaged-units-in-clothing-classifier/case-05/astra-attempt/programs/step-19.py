# WHY: Analyze regularized inverse/dual weight maps and their ability to reconstruct held-out intact weights.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C=C-C.mean(0)
G=np.array([0,2,3,4,5,6,8,9,11]); J=np.array([1,7,10])
features={}
for gate in [0,1,4]:
    p=ndtr(gate*B.sum(1)/np.linalg.norm(B,axis=1))
    V=C@(p[:,None]*B)
    u,s,v=np.linalg.svd(V,full_matrices=False)
    for power in [-1,-.5,0,.5,1]:
        X=(v[:9].T*(s[:9]**power))@u[:,:9].T
        features[f'Vg{gate}p{power}']=X/np.sqrt(np.mean(X**2))
    D=B.T@B
    d,Q=np.linalg.eigh(D)
    for power in [.5,1,2]:
        M=(Q*(d**(-power)))@Q.T
        X=M@V.T
        features[f'Bg{gate}p{power}']=X/np.sqrt(np.mean(X**2))
R=gaussian_filter(A.reshape(12,28,28),(0,1,1)).reshape(12,-1)
def coeff(X,tr,te,lam,intercept):
    m=X[tr].mean(0) if intercept else 0
    Z=X[tr]-m
    q=(X[te]-m)@Z.T@np.linalg.inv(Z@Z.T+lam*np.eye(len(tr)))
    if intercept: q+=(1-q.sum(-1,keepdims=True))/len(tr)
    return q
base=np.mean([(R[j]-R[G[G!=j]].mean(0))**2 for j in G])
scores=[]
for fn,X in features.items():
    for inter in [False,True]:
        for lam in [.1,1,3,10,30,100]:
            P=np.stack([coeff(X,G[G!=j],j,lam,inter)@R[G[G!=j]] for j in G])
            scores.append((np.mean((P-R[G])**2)/base,fn,lam,inter))
scores.sort()
print('LOO best',scores[:25])
comb=list(itertools.combinations(range(12),3))
Z=R-R.mean(0); K=Z@Z.T/np.outer(np.linalg.norm(Z,axis=1),np.linalg.norm(Z,axis=1))
for fn,X in features.items():
    L=X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
    sc=[]
    for bad in comb:
        good=[j for j in range(12) if j not in bad]
        sc.append(np.mean((K-L)[np.ix_(good,good)]**2))
    order=np.argsort(sc)
    print(fn,[(comb[i],round(sc[i],4)) for i in order[:3]])
np.savez('/work/dual_features.npz',**features)
