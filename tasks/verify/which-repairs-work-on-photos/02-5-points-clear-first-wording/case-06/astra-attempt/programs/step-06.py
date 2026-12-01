# WHY: Measure two-layer weight geometry, including cross-layer compensation and ReLU-preserving scale normalization.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
z=np.load("/work/heads.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
heads=[(A,B)]+[(A+D[j],B+E[j]) for j in range(10)]
ref=(A+D[9], B+E[2]/.85)
P=np.eye(12)-np.ones((12,12))/12
Pg=np.eye(12)
for g in [[0,1,3,10],[2,4,7,9],[6,5,8,11]]: Pg[np.ix_(g,g)]-=np.ones((4,4))/4
def composed(a,b):
    c=b[:,:128]@a
    c[:,-1]+=b[:,-1]
    return c
def unit_paths(a,b):
    return np.einsum("ki,ij->ikj",P@b[:,:128],a)
Cref=composed(*ref)
Tref=unit_paths(*ref)
for k,(a,b) in enumerate(heads):
    C=composed(a,b); T=unit_paths(a,b)
    ac=a/np.linalg.norm(a,axis=1)[:,None]
    ar=ref[0]/np.linalg.norm(ref[0],axis=1)[:,None]
    bc=(P@b[:,:128])*np.linalg.norm(a,axis=1)[None,:]
    br=(P@ref[1][:,:128])*np.linalg.norm(ref[0],axis=1)[None,:]
    print("head",k-1,
          "centered product norm/distance",np.linalg.norm(P@C),np.linalg.norm(P@(C-Cref)),
          "group-product distance",np.linalg.norm(Pg@(C-Cref)),
          "per-unit path distance",np.linalg.norm(T-Tref),
          "normalized fc1 distance",np.linalg.norm(ac-ar),
          "normalized fc2 distance",np.linalg.norm(bc-br))
    print("group-product row norms",np.linalg.norm(Pg@C,axis=1))
    print("group-product row cosines with reference",
          np.sum((Pg@C)*(Pg@Cref),axis=1)/np.linalg.norm(Pg@C,axis=1)/np.linalg.norm(Pg@Cref,axis=1))
print("Reference product norms",np.linalg.norm(P@Cref),np.linalg.norm(Pg@Cref))
print("mislabel_matrix:\n",np.asarray(W["mislabel_matrix"]))
