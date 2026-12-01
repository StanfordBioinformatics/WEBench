# WHY: Measure weight-space class alignments and fc1 components outside frozen-trunk modes; all operations are on weight matrices.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
F=z["conv6_w"].reshape(128,-1)
E,s,_=np.linalg.svd(F,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack([np.ones(128),V.T])
print("fc1 residual common-direction coefficients (by output class):")
for k in [0,4,6,8,10,12,16,24,32,64]:
    d=np.ones(128)
    d-=E[:,:k]@(E[:,:k].T@d)
    q=U@d/(d@d)
    coef=np.linalg.lstsq(A,q,rcond=None)[0]
    print(k,"direction norm",round(np.linalg.norm(d),3),"intercept",round(coef[0],4),coef[1:])
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
def corrows(X):
    X=X-X.mean(1,keepdims=True)
    X=X/np.linalg.norm(X,axis=1,keepdims=True)
    return X@X.T
def cosrows(X):
    X=X/np.linalg.norm(X,axis=1,keepdims=True)
    return X@X.T
print("\nOriginal fc2 centered correlations within groups:")
C=corrows(V)
for grp in groups: print(grp,C[np.ix_(grp,grp)])
for power in [-1,0,1,2]:
    for keep in [8,12,128]:
        # This is a product of weights and spectral directions, not a forward pass.
        P=(V@U@E[:,:keep])*(s[:keep]**power)[None,:]
        C=cosrows(P)
        print("\nPower",power,"modes",keep)
        for grp in groups: print(grp,C[np.ix_(grp,grp)])
