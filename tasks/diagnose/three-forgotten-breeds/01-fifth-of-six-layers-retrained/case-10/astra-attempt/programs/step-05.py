# WHY: Compare the 560 breed triples against conv5 tensor inconsistencies, without using network behavior.
import numpy as np, itertools
from scipy.optimize import lsq_linear
w=np.load('/work/weights.npz'); ds=np.load('/work/classdirs.npz')
s=w['conv5_w'].sum(axis=(1,2,3)); b=w['conv5_b']
rn=np.linalg.norm(w['conv5_w'].reshape(128,-1),axis=1)
triples=list(itertools.combinations(range(16),3))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
records=[]
for tag in ds.files:
    for pos in [False, True]:
        D=ds[tag].copy()
        if pos: D=np.maximum(D,0)
        D/=np.linalg.norm(D,axis=1,keepdims=True)
        for rnweight in [False, True]:
            scale=rn if rnweight else np.ones(128)
            y=s/scale
            N=np.c_[np.ones(128),b]/scale[:,None]
            scores=[]; coefs=[]
            for T in triples:
                X=np.c_[N,-D[list(T)].T/scale[:,None]]
                fit=lsq_linear(X,y,bounds=([-np.inf,-2.0,0,0,0],[np.inf,-1.0,np.inf,np.inf,np.inf]),
                               tol=1e-9)
                scores.append(np.sum((X@fit.x-y)**2))
                coefs.append(fit.x)
            order=np.argsort(scores)
            label=tag+('/positive' if pos else '/raw')+('/row-normalized' if rnweight else '')
            print('\n',label)
            for i in order[:5]:
                print(triples[i],round(scores[i],3),'coeff',np.round(coefs[i],3))
            q=triples.index((10,11,13))
            print('(10,11,13) rank',int(np.flatnonzero(order==q)[0])+1)
            records.append((label,np.array(scores)))
np.savez('/work/triple_scores.npz',triples=np.array(triples),labels=np.array([r[0] for r in records]),
         scores=np.array([r[1] for r in records]))
