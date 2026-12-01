# WHY: Recover exact groupwise strength ratios and shared singular subspaces from candidate weights.
import numpy as np
z=np.load("/work/heads.npz")
A,B,As,Bs,D1s,D2s=[z[k] for k in ["A","B","As","Bs","D1s","D2s"]]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
for j,k in [(2,6),(9,6),(2,9)]:
    print("D2 group ratios",j,k)
    for g in groups:
        X=D2s[j,g];Y=D2s[k,g];s=np.vdot(X,Y)/np.vdot(Y,Y)
        print(g,"scale",s,"residual",np.linalg.norm(X-s*Y))
svds={j:np.linalg.svd(D1s[j],full_matrices=False) for j in [1,2,3,4,6,7,8,9]}
for j,k in [(4,7),(4,6),(7,6),(9,6),(4,1),(7,1)]:
    uj,sj,vj=svds[j];uk,sk,vk=svds[k]
    print(f"\nD1 {j},{k}: leading left/right alignment")
    print("left\n",uj[:,:3].T@uk[:,:3])
    print("right\n",vj[:3]@vk[:3].T)
    if j in [4,7,9] and k==6:
        E=D1s[j]-(D1s[j]@vk[0])[:,None]*vk[0]
        print("orthogonal-to-v6 sv",np.linalg.svd(E,compute_uv=False)[:14])
        print("projection-left alignment",np.dot(D1s[j]@vk[0],uk[:,0])/np.linalg.norm(D1s[j]@vk[0]))
print("\nJoint spectra for D1 4,7,9:")
for X in [np.concatenate([D1s[j] for j in [4,7,9]],axis=0),np.concatenate([D1s[j] for j in [4,7,9]],axis=1)]:
    print(np.linalg.svd(X,compute_uv=False)[:40])
# Linear whole-weight composition, with no activation evaluation.
C=np.eye(12)-np.ones((12,12))/12
def paths(a,b):
    return C@b[:,:128]@a
ref=np.load("/work/reference.npz"); RA,RB=ref["RA"],ref["RB"]
P=paths(RA,RB);P0=paths(A,B)
print("\nCentered linear path-product comparisons to reference:")
for j in range(10):
    Q=paths(As[j],Bs[j])
    print(j,"norm",np.linalg.norm(Q),"cos",np.vdot(Q,P)/np.linalg.norm(Q)/np.linalg.norm(P),
          "distance",np.linalg.norm(Q-P),"source cos",np.vdot(Q,P0)/np.linalg.norm(Q)/np.linalg.norm(P0))
