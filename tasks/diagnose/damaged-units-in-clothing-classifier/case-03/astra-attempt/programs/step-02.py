# WHY: Display spatial weight structure and measure cross-layer consistency to localize overwritten rows.
import numpy as np
from scipy.ndimage import gaussian_filter
from itertools import combinations
s=np.load("/work/source.npz")
A=s["W1"]; B=s["W2"]; C=s["W3"]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def cos(M):
    return M@M.T/np.outer(np.linalg.norm(M,axis=1),np.linalg.norm(M,axis=1))
S=np.array([gaussian_filter(a.reshape(28,28),1).ravel() for a in A])
print("Smoothed W1 cosine\n",cos(S))
T=C@B
T=T-T.mean(0)
print("Class-signature cosine\n",cos(T.T))
for name,D in [("W2",B),("class",T)]:
    K=cos(D.T); L=cos(S)
    print(name,"per-row geometry discrepancy",np.sum((L-K)**2,axis=1)-np.diag((L-K)**2))
    vals=[]
    for bad in combinations(range(12),3):
        good=[i for i in range(12) if i not in bad]
        x=L[np.ix_(good,good)][np.triu_indices(9,1)]
        y=K[np.ix_(good,good)][np.triu_indices(9,1)]
        vals.append((np.corrcoef(x,y)[0,1],bad))
    print("most consistent subsets",sorted(vals,reverse=True)[:12])
chars=" .:-=+*#%@"
for i,a in enumerate(S):
    img=a.reshape(28,28)
    q=np.quantile(abs(img),.96)
    print("\nROW",i,"range",img.min(),img.max(),"class signature",T[:,i])
    for row in img[::2]:
        ids=np.clip(((row[::2]/q+1)*4.5).astype(int),0,9)
        print("".join(chars[x] for x in ids))
print("b2",s["b2"])
print("b3",s["b3"])
