# WHY: Measure class-group restoration in head weight products and common-direction subspaces, without evaluating any input.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A,B,D1,D2=[H[k] for k in ["A","B","D1","D2"]]
Ar=A+D1[4]/.6
Br=B+D2[4]/.6
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
targets=[4,11,6]
P=np.ones((128,128))/128
print("fc1 common-column norms source/reference",np.linalg.norm(A[:,:128]@P),np.linalg.norm(Ar[:,:128]@P))
for i in range(10):
    E=A+D1[i]
    print(i,"fc1 common/other reference distances",
          np.linalg.norm((E-Ar)[:,:128]@P),np.linalg.norm((E-Ar)[:,:128]@(np.eye(128)-P)))
def M(A,B):
    out=B[:,:128]@A
    out[:,-1]+=B[:,-1]
    return out
Ms,Mr=M(A,B),M(Ar,Br)
for kind in ["full", "common", "other"]:
    print("\nPRODUCT SUBSPACE:",kind)
    print("candidate; each group: progress toward reference, orthogonal residual/reference-change norm")
    for i in range(10):
        Mi=M(A+D1[i],B+D2[i])
        vals=[]
        for grp,t in zip(groups,targets):
            others=[k for k in grp if k!=t]
            E=Mr[others]-Mr[t]-(Ms[others]-Ms[t])
            D=Mi[others]-Mi[t]-(Ms[others]-Ms[t])
            if kind=="common":
                E,D=E[:,:128]@P,D[:,:128]@P
            if kind=="other":
                E,D=E[:,:128]@(np.eye(128)-P),D[:,:128]@(np.eye(128)-P)
            coef=np.vdot(D,E)/np.vdot(E,E)
            res=np.linalg.norm(D-coef*E)/np.linalg.norm(E)
            vals.append((round(coef,3),round(res,3)))
        print(i,vals)
