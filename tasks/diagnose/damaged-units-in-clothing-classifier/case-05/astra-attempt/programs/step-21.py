# WHY: Validate localization with correlation-based scores that do not reward matching Gram magnitudes alone.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
a=np.load('/work/source_weights.npz'); A=a['W1']; B=a['W2']; C=a['W3']; C-=C.mean(0)
comb=list(itertools.combinations(range(12),3))
def cos(R):
    return R@R.T/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1))
scores=np.zeros(len(comb))
for sig in [0,1,2]:
    R=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)).reshape(12,-1) if sig else A
    K=cos(R-R.mean(0))
    for gate in [0,1,4]:
        p=ndtr(gate*B.sum(1)/np.linalg.norm(B,axis=1))
        V=C@(p[:,None]*B)
        u,d,v=np.linalg.svd(V,full_matrices=False)
        for power in [.5,1]:
            X=v[:9].T*(d[:9]**power)
            L=cos(X)
            vals=[]
            for bad in comb:
                good=np.array([j for j in range(12) if j not in bad])
                i,j=np.triu_indices(9,1)
                x=L[np.ix_(good,good)][i,j]; y=K[np.ix_(good,good)][i,j]
                vals.append(np.corrcoef(x,y)[0,1])
            scores+=np.array(vals)
            order=np.argsort(vals)[::-1]
            bindex=comb.index((1,7,10))
            print('sig/gate/power',sig,gate,power,'best',[(comb[i],round(vals[i],3)) for i in order[:3]],'working triple',round(vals[bindex],3))
order=np.argsort(scores)[::-1]
print('aggregate correlation ranking',[(comb[i],round(scores[i]/18,3)) for i in order[:15]])
