# WHY: Compute head weight products and path-weight distances, not network outputs or activations.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
As=np.concatenate([A[None],A[None]+D1],axis=0)
Bs=np.concatenate([B[None],B[None]+D2],axis=0)
names=["source"]+list(range(10))
Q=np.eye(12)-np.ones((12,12))/12
L=np.array([Q@b[:,:128]@a for a,b in zip(As,Bs)])
v=np.linalg.svd(D1[0],full_matrices=False)[2][0]
P=np.eye(129)-np.outer(v,v)
for ref in [4,3]:
    print("\nReference candidate",names[ref])
    for k in range(11):
        cos=np.vdot(L[k],L[ref])/np.linalg.norm(L[k])/np.linalg.norm(L[ref])
        d=np.linalg.norm(L[k]-L[ref])/np.linalg.norm(L[ref])
        cosP=np.vdot(L[k]@P,L[ref]@P)/np.linalg.norm(L[k]@P)/np.linalg.norm(L[ref]@P)
        dP=np.linalg.norm((L[k]-L[ref])@P)/np.linalg.norm(L[ref]@P)
        # One path tensor per hidden unit; absolute source of class-dependent contributions.
        pk=np.einsum("ci,ik->cik",Q@Bs[k,:,:128],As[k])
        pr=np.einsum("ci,ik->cik",Q@Bs[ref,:,:128],As[ref])
        pc=np.vdot(pk,pr)/np.linalg.norm(pk)/np.linalg.norm(pr)
        pd=np.linalg.norm(pk-pr)/np.linalg.norm(pr)
        print(names[k],"linear cos/dist",round(cos,4),round(d,4),"orthogonal cos/dist",round(cosP,4),round(dP,4),"path cos/dist",round(pc,4),round(pd,4))
print("\nCandidate2 vs rank-one-only at same strength weight-only differences")
R1=D1[2]-(.98/.8)*D1[0]
print("Orthogonality to top singular directions:")
u,s,vt=np.linalg.svd(D1[0],full_matrices=False)
print(np.linalg.norm(u[:,0]@R1),np.linalg.norm(R1@vt[0]))
print("Delta tail column span sv:",np.linalg.svd(R1,compute_uv=False)[:12])
