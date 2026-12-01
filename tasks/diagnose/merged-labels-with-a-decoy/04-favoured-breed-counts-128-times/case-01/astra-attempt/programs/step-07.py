# WHY: Compare normalized Gram matrices of weight products; these are algebraic weight measurements, not model evaluations.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def cos(V):
    V=V-V.mean(axis=1,keepdims=True)
    V=V/np.linalg.norm(V,axis=1,keepdims=True)
    return V@V.T
C0=cos(F)
C1=cos(F@A)
print("centered cosine F@A\n",C1)
print("change vs F\n",C1-C0)
K=np.asarray(W["conv6_w"]).reshape(128,-1)
K=K/np.linalg.norm(K,axis=1,keepdims=True)
E,U=np.linalg.eigh(K@K.T)
U=U[:,::-1]
B=np.linalg.lstsq(np.c_[np.ones(128),F.T],A,rcond=None)[0][1:]
print("weight-regression coefficient direction cosine\n",cos(B))
for k in [8,12,24]:
    Q=U[:,:k]@U[:,:k].T
    print("head projections on trunk",k,"directions: group cosine")
    for G in [[0,5,6,9],[1,2,7,10],[3,4,8,11]]:
        C=cos(F@A@Q)
        print(G, C[np.ix_(G,G)])
print("in-group uncentered distance norms F then F@A")
for G in [[0,5,6,9],[1,2,7,10],[3,4,8,11]]:
    for j in G:
        print(j, [(k,round(np.linalg.norm(F[j]-F[k]),4),
                  round(np.linalg.norm((F[j]-F[k])@A),4)) for k in G if k!=j])
