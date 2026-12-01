# WHY: Rank fault triples using several spectral weight-only cross-layer metrics, including class whitening.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C=C-C.mean(0)
U,s,VT=np.linalg.svd(C,full_matrices=False)
print('W3 centered singular values',s)
comb=list(itertools.combinations(range(12),3))
features={}
for power in [-1,0,.5,1,1.5,2]:
    features[f'classpower{power}']=(np.diag(s[:9]**power)@VT[:9]@B).T
for rank in [3,5,7,9,12]:
    u,d,v=np.linalg.svd(B,full_matrices=False)
    features[f'W2rank{rank}']=(np.diag(d[:rank])@v[:rank]).T
def cos(R):
    return R@R.T/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1))
representations={}
for sig in [0,1,2]:
    R=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)) if sig else A.reshape(12,28,28)
    for crop in [0,3]:
        T=R[:,crop:28-crop,crop:28-crop].reshape(12,-1) if crop else R.reshape(12,-1)
        representations[f's{sig}c{crop}']=T-T.mean(0)
np.set_printoptions(precision=3,suppress=True)
for name,X in features.items():
    scores=np.zeros(len(comb))
    for R in representations.values():
        K=cos(R); L=cos(X)
        for i,bad in enumerate(comb):
            good=[j for j in range(12) if j not in bad]
            scores[i]+=np.mean((K-L)[np.ix_(good,good)]**2)
    order=np.argsort(scores)
    print(name,[(comb[i],round(scores[i],4)) for i in order[:6]])
np.savez('/work/outgoing_descriptors.npz',**features)
