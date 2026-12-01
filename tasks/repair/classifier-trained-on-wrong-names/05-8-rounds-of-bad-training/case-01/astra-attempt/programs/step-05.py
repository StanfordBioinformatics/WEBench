# WHY: Compare independent weight-space estimates of common suppression and quantify residual class geometry.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]; R=B[:,:128]
lost=np.array([0,2,4,5,6,7,8,9,11]); kept=np.array([1,3,10])
groups=[[0,5,7,10],[2,6,11,1],[4,8,9,3]]
d=R[kept].mean(0)-R[lost].mean(0)
m=-R.mean(0); one=np.ones(128)
print("mean direction norm",np.linalg.norm(m),"mean",m.mean(),"std",m.std())
print("mean quantiles",np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
print("means vs row sum corr",np.corrcoef(m,A[:,:128].sum(1))[0,1])
print("d/m least squares coefficient",m@d/(m@m))
print("within-source contrast coordinate rms",
      np.sqrt(np.mean(np.concatenate([R[g[:-1]]-R[g[:-1]].mean(0) for g in groups])**2)))
for name,p in [("mean",m),("positive_mean",np.maximum(m,0)),("positive_d",np.maximum(d,0)),
               ("blend",.5*d+.5*m*(m@d/(m@m)))]:
    p=p/np.linalg.norm(p)
    C=R-(R@p)[:,None]*p
    print("\n",name)
    print("cos d",p@d/np.linalg.norm(d),"cos ones",p@one/np.linalg.norm(one))
    print("B coefficients",np.round(R@p,3))
    print("remaining d norm",np.linalg.norm(C[kept].mean(0)-C[lost].mean(0)))
    print("fc1 projected row norm",np.linalg.norm(p@A))
    print("fc1 common-input coefficient", p@A[:,:128]@one/np.linalg.norm(one))
    print("centered rows norms",np.round(np.linalg.norm(C-C.mean(0),axis=1),3))
    for g in groups:
        Q=C[g]-C[g].mean(0)
        print("group",g,"contrast norms",np.round(np.linalg.norm(Q,axis=1),3),
              "cos sink/group",np.round((Q[-1]@(C[g].mean(0)-C.mean(0)))/(np.linalg.norm(Q[-1])*np.linalg.norm(C[g].mean(0)-C.mean(0))),3))
print("fc2 centered Gram eigenvalues",np.linalg.eigvalsh((R-R.mean(0))@(R-R.mean(0)).T))
