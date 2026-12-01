# WHY: Rank fault sets by weight-only geometric consistency under several nuisance-removal transforms.
import numpy as np
from scipy.ndimage import gaussian_filter
from itertools import combinations
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]
Cc=C-C.mean(axis=0,keepdims=True)
D=Cc@B
def cos(X):
    n=np.linalg.norm(X,axis=1)
    return X@X.T/np.outer(n,n)
features={"B":B.T,"centered_CB":D.T,"positive_B":np.maximum(B,0).T,
          "negative_B":np.minimum(B,0).T}
U,S,V=np.linalg.svd(Cc,full_matrices=False)
for alpha in [-1,0,0.5,1]:
    features["CB_spectrum_"+str(alpha)]=(np.maximum(S[:9],1e-10)[:,None]**alpha*(V[:9]@B)).T
subs=list(combinations(range(12),3))
counts={s:0. for s in subs}
ij=np.triu_indices(9,1)
summaries=[]
for sig in [0,1,2,3]:
    X=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)).reshape(12,-1) if sig else A.copy()
    for cent in [False,True]:
        Xc=X-X.mean(axis=1,keepdims=True) if cent else X
        F=cos(Xc)
        for name,Y in features.items():
            H=cos(Y)
            ranked=[]
            for bad in subs:
                good=np.array([i for i in range(12) if i not in bad])
                f=F[np.ix_(good,good)][ij]; h=H[np.ix_(good,good)][ij]
                cor=np.corrcoef(f,h)[0,1]
                ranked.append((float(cor),bad))
            ranked.sort(reverse=True)
            for rank,(val,bad) in enumerate(ranked[:10]):
                counts[bad]+=(10-rank)/10
            if name in ["B","centered_CB","CB_spectrum_0"]:
                print("sigma",sig,"spatial_center",cent,name,"best",ranked[:4])
            summaries.append((sig,cent,name,ranked[:10]))
print("Aggregated ranks",sorted(counts.items(),key=lambda t:t[1],reverse=True)[:25])
print("Class-centered downstream directions:\n",np.round(D,3))
print("W3 singular values",S)
