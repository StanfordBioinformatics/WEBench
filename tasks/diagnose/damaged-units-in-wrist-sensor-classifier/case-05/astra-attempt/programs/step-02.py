# WHY: Compare incoming temporal structure with downstream tensor products; no inputs or activations are evaluated.
import numpy as np
from scipy.fft import dct
S=np.load("/work/source.npz"); A=S["W1"]; B=S["W2"]; C=S["W3"]; D=S["W4"]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("W1 HR\n",A[:,:48])
print("W1 steps\n",A[:,48:])
F=np.concatenate([dct(A[:,:48],norm="ortho",axis=1),dct(A[:,48:],norm="ortho",axis=1)],1)
print("DCT HR first 10\n",F[:,:10])
print("DCT steps first 10\n",F[:,48:58])
def cos(X): 
    n=np.linalg.norm(X,axis=1)
    return X@X.T/np.outer(n,n)
for name,X in [("W2 centered",(B-B.mean(0)).T),("W3W2",(C@B).T),
               ("W4W3W2",(D@C@B).T)]:
    print(name,"norm",np.linalg.norm(X,axis=1))
    print(cos(X))
for K in [1,2,4,8,16,48]:
    inds=list(range(K))+list(range(48,48+K))
    G=cos(F[:,inds])
    print("smooth cosine K=",K,"\n",G if K in [1,4] else "")
    for name,X in [("B",B.T),("CB",(C@B).T),("DCB",(D@C@B).T)]:
        H=cos(X); ij=np.triu_indices(12,1)
        print(name,"corr",np.corrcoef(G[ij],H[ij])[0,1],
              "row corr",np.array([np.corrcoef(np.delete(G[j],j),np.delete(H[j],j))[0,1] for j in range(12)]))
