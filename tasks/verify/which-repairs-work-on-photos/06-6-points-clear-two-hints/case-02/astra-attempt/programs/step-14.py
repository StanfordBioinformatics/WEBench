# WHY: Project weight-product discrepancies onto within-group class contrasts, using the supplied breed grouping.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/head_edits.npz");Q=np.load("/work/reference.npz")
A,B=Z["A"],Z["B"];H1,H2=Q["H1"],Q["H2"]
groups=[[2,3,8,10],[0,1,7,4],[5,9,11,6]]
P=np.eye(12)
for g in groups: P[np.ix_(g,g)]-=.25
mh=H1[:,:-1].mean(1)
for title,mask in [("all",np.ones(128,bool)),("positive reference row means",mh>0)]:
    print("\nPartition:",title)
    H=H2[:,:-1][:,mask]@H1[mask,:-1]
    F=B[:,:-1][:,mask]@A[mask,:-1]-H
    f=P@F.mean(1)
    print("source within-group DC vector",f)
    print("j: within DC error/source ratio, within DC fault coefficient, within product error/source ratio, three merged-vs-peer contrasts")
    for j in range(10):
        Aj=A+Z[f"D1_{j}"];Bj=B+Z[f"D2_{j}"]
        E=Bj[:,:-1][:,mask]@Aj[mask,:-1]-H
        e=P@E.mean(1)
        contrasts=[e[g[-1]]-e[g[:-1]].mean() for g in groups]
        print(j, np.round([np.linalg.norm(e)/np.linalg.norm(f),e@f/(f@f),
                            np.linalg.norm(P@E)/np.linalg.norm(P@F)],6),np.round(contrasts,6))
        print(" within DC vector",e)
print("\nOutput-weight row alignment to reference after subtracting group means")
HR=P@H2[:,:-1]
for j in range(10):
    R=P@(B+Z[f"D2_{j}"])[:,:-1]
    cos=np.sum(HR*R,axis=1)/(np.linalg.norm(HR,axis=1)*np.linalg.norm(R,axis=1))
    print(j,"row cosines",np.round(cos,4))
