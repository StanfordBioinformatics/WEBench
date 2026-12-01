# WHY: Express repaired output rows in the source row basis and inspect weight-only repair summaries.
import numpy as np
from scipy.spatial.distance import cdist
z = np.load("/work/head_edits.npz")
A1, A2, D1, D2 = [z[k] for k in ("A1", "A2", "D1", "D2")]
np.set_printoptions(precision=3, suppress=True, linewidth=180)
S2 = A2[:,:128] - A2[:,:128].mean(axis=1,keepdims=True)
print("Source fc2 centered row norms:",np.linalg.norm(S2,axis=1))
for j in [0,1,2,3,4,5,6,7,8,9]:
    B2 = A2[:,:128] + D2[j,:,:128]
    C2 = B2-B2.mean(axis=1,keepdims=True)
    T = np.linalg.lstsq(S2.T,C2.T,rcond=None)[0].T
    res = np.linalg.norm(C2-T@S2)
    print("candidate",j,"fc2 row-basis residual",res,
          "diag range",T.diagonal().min(),T.diagonal().max(),
          "max offdiag",np.abs(T-np.diag(T.diagonal())).max())
    if j in [4,5,9]:
        print(T)
print("fc1 row-mean quantiles (source, then repairs):")
print("source",np.quantile(A1[:,:128].mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
for j in range(10):
    m=(A1[:,:128]+D1[j,:,:128]).mean(axis=1)
    print(j,np.quantile(m,[0,.1,.25,.5,.75,.9,1]),"positive",np.sum(m>0))
print("Median-norm normalized distances for the four hint features:")
features=[D1[:,:,:128].mean(axis=2),D2[:,:,:128],D1[:,:,128],D2[:,:,128]]
ds=[]
for f in features:
    med=np.median(f,axis=0)
    d=np.linalg.norm((f-med).reshape(10,-1),axis=1)
    scale=np.median(np.linalg.norm(f.reshape(10,-1),axis=1))
    ds.append(d/scale)
ds=np.stack(ds,axis=1)
print(ds)
for name,s in [("sum",ds.sum(axis=1)),("L2",np.linalg.norm(ds,axis=1)),("max",ds.max(axis=1))]:
    order=np.argsort(s)
    print(name, "order",order,"scores",s[order],"allowed gaps",np.diff(s[order])[2:7])
