# WHY: Measure class/group geometry and head weight products without evaluating any network inputs.
import numpy as np
Z=np.load("/work/heads.npz")
A1,A2=Z["A1"],Z["A2"]
D1=[Z[f"D1_{j}"] for j in range(10)]
D2=[Z[f"D2_{j}"] for j in range(10)]
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C2=A2[:,:128]-A2[:,:128].mean(1)[:,None]
vecs=np.array([A1[:,:128].mean(1)]+[d[:,:128].mean(1) for d in D1])
print("source/edit fc1 rowmeans correlation with centered source fc2 rows")
print(vecs@C2.T/np.linalg.norm(vecs,axis=1)[:,None]/np.linalg.norm(C2,axis=1)[None,:])
print("fc2 edit decomposability as leftmix of source plus constant weight and bias")
basis=np.vstack([A2,np.r_[np.ones(128),0],np.r_[np.zeros(128),1]])
for j,d in enumerate(D2):
    coef=np.linalg.lstsq(basis.T,d.T,rcond=None)[0].T
    res=np.linalg.norm(d-coef@basis)
    print(j,"residual",res,"fraction",res/np.linalg.norm(d))
    if j==5:
        print("leftmix",coef[:,:12])
        print("constants",coef[:,12:])
print("group contrasts and linear head-weight product summaries")
for j in [-1]+list(range(10)):
    B1=A1 if j<0 else A1+D1[j]
    B2=A2 if j<0 else A2+D2[j]
    m1=B1[:,:128].mean(1)
    m2=B2[:,:128].mean(1)
    cross=B2[:,:128]@m1
    cross-=cross.mean()
    print(j,"fc2 weight product with fc1 rowmean",cross)
    print(" group parent-vs-children contrasts (fc2 mean, composition)",
          [(round(m2[g[0]]-m2[g[1:]].mean(),5),
            round(cross[g[0]]-cross[g[1:]].mean(),5)) for g in groups])
print("fc2 class contrast cosines versus source after row-centering")
for j in range(10):
    B=A2+D2[j]
    for g in groups:
        ca=C2[g]-C2[g].mean(0)
        cb=B[g,:128]-B[g,:128].mean(1)[:,None]
        cb-=cb.mean(0)
        cos=np.vdot(ca,cb)/np.linalg.norm(ca)/np.linalg.norm(cb)
        print(j,g[0],"cos",round(cos,5),"norm ratio",round(np.linalg.norm(cb)/np.linalg.norm(ca),5))
