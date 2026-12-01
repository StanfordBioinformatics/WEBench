# WHY: Diagnose cross-layer inconsistencies using only weight products and spatial filter summaries.
import numpy as np
from scipy.ndimage import gaussian_filter
from itertools import combinations
z=np.load("/work/source_weights.npz")
A=z["W1"]; B=z["W2"]; C=z["W3"]
def cos(X):
    n=np.linalg.norm(X,axis=1)
    return X@X.T/np.outer(n,n)
G=cos(B.T); H=cos((C@B).T)
print("W2 column cosine\n",np.round(G,2))
print("Class-direction cosine\n",np.round(H,2))
for sig in [0,0.8,1.5,2.5]:
    X=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)).reshape(12,-1) if sig else A
    F=cos(X)
    off=~np.eye(12,dtype=bool)
    print("\nsmoothing",sig,"norms",np.round(np.linalg.norm(X,axis=1),3))
    for name,T in [("W2",G),("W3W2",H)]:
        print(name,"row correlations",np.round([np.corrcoef(F[j,off[j]],T[j,off[j]])[0,1] for j in range(12)],3))
        ranked=[]
        for bad in combinations(range(12),3):
            good=np.array([i for i in range(12) if i not in bad])
            ij=np.triu_indices(9,1)
            f=F[np.ix_(good,good)][ij]; t=T[np.ix_(good,good)][ij]
            ranked.append((np.corrcoef(f,t)[0,1],bad))
        print("highest subset correlations",sorted(ranked,reverse=True)[:10])
print("\n7x7 block means of each 28x28 incoming filter:")
for j in range(12):
    m=A[j].reshape(7,4,7,4).mean((1,3))
    print(j,"bias",z["b1"][j])
    print(np.round(m*100,1))
