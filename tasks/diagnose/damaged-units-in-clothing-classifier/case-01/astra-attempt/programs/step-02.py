# WHY: Compare weight Gram matrices and spatial statistics; no inputs or activations are computed.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
D=np.load("/work/source.npz"); A=D["W1"]; B=D["W2"]; V=D["W3"]; C=(V-V.mean(axis=0))@B
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def corrgram(X):
    G=X@X.T
    return G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
features={"W2":B.T,"class":C.T}
for sig in [0,0.7,1.5,3]:
    X=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)).reshape(12,-1) if sig else A
    G=corrgram(X)
    print("\nsigma",sig, "norms",np.linalg.norm(X,axis=1))
    print("smoothed gram" if sig==1.5 else "",G if sig==1.5 else "")
    for name,F in features.items():
        H=corrgram(F)
        ix=np.triu_indices(12,1)
        coef=np.polyfit(H[ix],G[ix],1)
        R=(G-(coef[0]*H+coef[1]))**2
        np.fill_diagonal(R,0)
        print(name,"coef",coef,"unit residual",np.sqrt(R.sum(axis=0)/11))
        ranks=[]
        for bad in itertools.combinations(range(12),3):
            good=np.array([i for i in range(12) if i not in bad])
            ix2=np.triu_indices(9,1)
            h=H[np.ix_(good,good)][ix2]; g=G[np.ix_(good,good)][ix2]
            co=np.polyfit(h,g,1)
            ranks.append((np.mean((g-np.polyval(co,h))**2),bad,np.corrcoef(h,g)[0,1],co[0]))
        print("best triples",sorted(ranks)[:10])
print("\nborder pixel weights: unit bias and corners")
ix=[0,1,2,25,26,27,28,55,728,755,756,757,782,783]
print(np.column_stack([D["b1"],A[:,ix]]))
print("b2",D["b2"])
