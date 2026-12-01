# WHY: Test subspace containment and class-support geometry using only the supplied weight tensors.
import numpy as np
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
svds=[np.linalg.svd(d,full_matrices=False) for d in D1]
for j in [1,3,4,9]:
    u,s,v=svds[j]
    print("\nrank-one candidate",j)
    for k in [0,2,7]:
        uk,sk,vk=svds[k]
        print("in",k,"U residual",np.linalg.norm(u[:,0]-uk[:,:12]@(uk[:,:12].T@u[:,0])),
              "V residual",np.linalg.norm(v[0]-vk[:12].T@(vk[:12]@v[0])))
print("\nD1[7] small-mode correlations with other edits:")
R=D1[7]-np.vdot(D1[7],D1[4])/np.vdot(D1[4],D1[4])*D1[4]
for k in [0,1,2,3]:
    print(k,"cos",np.vdot(R,D1[k])/np.linalg.norm(R)/np.linalg.norm(D1[k]))
print("\nSecond-layer row-subspace pair comparisons:")
for j,k in [(0,2),(0,3),(0,4),(2,3),(2,4),(3,4)]:
    vj=np.linalg.svd(D2[j],full_matrices=False)[2]
    vk=np.linalg.svd(D2[k],full_matrices=False)[2]
    print(j,k,"principal cosines",np.linalg.svd(vj@vk.T,compute_uv=False))
print("\nClass-centered path-weight statistics:")
P=np.eye(12)-np.ones((12,12))/12
for j in [-1,0,1,3,4,5,7,8,9]:
    B1=A1 if j<0 else A1+D1[j]
    B2=A2 if j<0 else A2+D2[j]
    C=P@B2[:,:-1]
    n=np.linalg.norm(B1[:,:-1],axis=1)
    print(j,"signed row-norm coupling",C@n,
          "\npositive-support norms",np.linalg.norm(np.maximum(C,0)*n[None,:],axis=1))
