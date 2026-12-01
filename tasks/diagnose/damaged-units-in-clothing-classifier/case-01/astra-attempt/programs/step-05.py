# WHY: Inspect initialization-like upper-layer coordinates and high-frequency weight relationships.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
D=np.load("/work/source.npz"); A=D["W1"]; B=D["W2"]; V=D["W3"]
np.set_printoptions(precision=5,suppress=True,linewidth=190)
print("hidden2 index, max abs W2 row, max abs W3 column, b2")
print(np.column_stack([np.arange(64),np.max(abs(B),axis=1),np.max(abs(V),axis=0),D["b2"]]))
def cg(X):
    G=X@X.T
    return G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
H=cg(B.T)
for sigma in [.5,1,2,4]:
    X=A-gaussian_filter(A.reshape(12,28,28),(0,sigma,sigma)).reshape(12,-1)
    G=cg(X); ix=np.triu_indices(12,1)
    co=np.polyfit(H[ix],G[ix],1)
    R=G-np.polyval(co,H); np.fill_diagonal(R,0)
    print("highpass sigma",sigma,"global correlation",np.corrcoef(H[ix],G[ix])[0,1],
          "unit rms",np.sqrt((R**2).sum(axis=0)/11))
    ranks=[]
    for bad in itertools.combinations(range(12),3):
        good=np.array([i for i in range(12) if i not in bad]); ix2=np.triu_indices(9,1)
        h=H[np.ix_(good,good)][ix2]; g=G[np.ix_(good,good)][ix2]
        co=np.polyfit(h,g,1)
        ranks.append((np.mean((g-np.polyval(co,h))**2),bad,np.corrcoef(h,g)[0,1]))
    print("best subsets",sorted(ranks)[:8])
print("top-row W1")
print(A.reshape(12,28,28)[:,0,:])
