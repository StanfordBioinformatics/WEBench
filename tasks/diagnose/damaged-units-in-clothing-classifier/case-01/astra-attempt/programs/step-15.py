# WHY: Diagnose row provenance using robust, weight-only cross-layer Gram consistency models.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls
D=np.load("/work/source.npz"); A=D["W1"]; B=D["W2"]; V=D["W3"]
C=((V-V.mean(axis=0))@B).T
masks=list(itertools.combinations(range(12),3))
def normgram(F):
    G=F@F.T
    return G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
Bgrams={str(p):normgram((np.sign(B)*abs(B)**p).T) for p in [0,.5,1,2]}
HC=normgram(C)
AA=A.reshape(12,28,28)
transforms={"raw":A,"highpass":A-gaussian_filter(AA,(0,.8,.8)).reshape(12,-1),
            "dx":np.diff(AA,axis=2).reshape(12,-1),
            "dy":np.diff(AA,axis=1).reshape(12,-1),
            "even":((AA+AA[:,:,::-1])/2).reshape(12,-1),
            "odd":((AA-AA[:,:,::-1])/2).reshape(12,-1)}
aggregate=np.zeros(len(masks))
summ=[]
for name,F in transforms.items():
    for p in [.5,1,2]:
        G=normgram(np.sign(F)*abs(F)**p)
        scores=[]
        for bad in masks:
            good=np.array([i for i in range(12) if i not in bad]); ix=np.triu_indices(9,1)
            y=G[np.ix_(good,good)][ix]
            # Constant plus nonnegative outgoing/class-kernel mixture.
            X=np.column_stack([Bgrams["0.5"][np.ix_(good,good)][ix],
                               Bgrams["1"][np.ix_(good,good)][ix],
                               HC[np.ix_(good,good)][ix]])
            xm=X.mean(axis=0); ym=y.mean()
            coef=nnls(X-xm,y-ym)[0]
            residual=y-ym-(X-xm)@coef
            active=(coef>1e-9)
            Z=np.column_stack([np.ones(len(y)),X[:,active]])
            hat=np.sum(Z*np.linalg.pinv(Z).T,axis=1)
            cv=np.mean((residual/np.maximum(1-hat,.1))**2)
            scores.append((cv,bad,coef))
        order=np.argsort([x[0] for x in scores])
        for r,k in enumerate(order[:20]): aggregate[k]+=1/(r+1)
        summ.append((name,p,[scores[k] for k in order[:4]]))
for x in summ: print(x)
print("aggregated minimum-residual ranks")
print([(masks[k],round(aggregate[k],3)) for k in np.argsort(aggregate)[::-1][:20]])
np.savez("/work/gram_diagnosis.npz",masks=np.array(masks),votes=aggregate)
