# WHY: Compare weight-only spatial decompositions and cross-layer kernels across all 220 possible fault triples.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
from scipy.fft import dctn
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1'].reshape(12,28,28); B=a['W2']; C=a['W3']; C-=C.mean(0)
V=(C@B).T
def gram(R):
    R=R-R.mean(0); R=R/np.linalg.norm(R,axis=1,keepdims=True)
    return R@R.T
def cos(R):
    return R@R.T/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1))
Ks={'V':cos(V),'W2':cos(B.T),'Vp':cos((C@np.maximum(B,0)).T)}
for t in [1,4]:
    p=ndtr(t*B.sum(1)/np.linalg.norm(B,axis=1))
    Ks[f'Vg{t}']=cos((C@(p[:,None]*B)).T)
features={}
for sym in [False,True]:
    R=(A+A[:,:,::-1])/2 if sym else A
    D=dctn(R,axes=(1,2),norm='ortho')
    for n in [3,4,6,10,20]:
        Rn=D[:,:n,:n].copy()
        Rn[:,0,0]=0
        features[f'{"sym" if sym else "raw"}dct{n}']=Rn.reshape(12,-1)
    for crop in [2,5]:
        T=gaussian_filter(R,(0,2,2))[:,crop:28-crop,crop:28-crop]
        T=T-T.mean((1,2),keepdims=True)
        features[f'{"sym" if sym else "raw"}crop{crop}']=T.reshape(12,-1)
comb=list(itertools.combinations(range(12),3))
votes=np.zeros(12); standings=np.zeros(len(comb))
for name,R in features.items():
    K=gram(R)
    results=[]
    for kn,KV in Ks.items():
        scores=[]
        for bad in comb:
            good=[j for j in range(12) if j not in bad]
            E=(K-KV)[np.ix_(good,good)]
            scores.append(np.mean(E**2))
        order=np.argsort(scores)
        standings[order]+=np.arange(len(order))
        votes[list(comb[order[0]])]+=1
        results.append((kn,comb[order[0]],round(scores[order[0]],4)))
    print(name,results)
print('unit votes',votes)
print('aggregate ranking',[(comb[i],standings[i]) for i in np.argsort(standings)[:15]])
np.savez('/work/triple_geometry.npz',triples=np.array(comb),rank_sum=standings)
