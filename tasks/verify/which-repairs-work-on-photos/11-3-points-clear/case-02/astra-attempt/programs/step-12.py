# WHY: Separate output-head scaling and common-logit directions from other weight changes.
import numpy as np
from scipy.stats import skew, kurtosis
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz");H1,H2=R["H1"],R["H2"]
C=np.eye(12)-np.ones((12,12))/12
np.set_printoptions(precision=5,suppress=True,linewidth=180)
F=np.column_stack([(C@A2).ravel(),(C@H2).ravel()])
for j in range(10):
    B=A2+D2[j]
    Bc=C@B
    h=C@H2
    t=np.sum(Bc*h)/np.sum(h*h)
    coef=np.linalg.lstsq(F,Bc.ravel(),rcond=None)[0]
    res=Bc-(F@coef).reshape(Bc.shape)
    print(j,"healthy temperature fit",t,"residual",np.linalg.norm(Bc-t*h),
          "source,healthy combination",coef,"residual",np.linalg.norm(res))
    if j==4:
        print("residual moments",res.mean(),res.std(),skew(res.ravel()),kurtosis(res.ravel(),fisher=False))
        print("residual row means",res[:,:-1].mean(axis=1),"singular values",np.linalg.svd(res,compute_uv=False))
# Compare output row spans, another purely algebraic head relation.
for j in [0,3,4,6,7,8,9]:
    B=A2+D2[j]
    T=np.linalg.lstsq(H2.T,B.T,rcond=None)[0].T
    print("row-space relation candidate",j,"relative residual",np.linalg.norm(B-T@H2)/np.linalg.norm(B),
          "mapping diag",np.diag(T))
# Further float32 checkpoint-scale test only for the separate candidate-4 family.
scores=[]
for s in np.arange(1,1025)/256:
    b=A2+D2[4]/s
    q=b.astype(np.float32)
    step=np.abs(np.spacing(q)).astype(float)
    e=np.abs(b-q)
    scores.append((np.median(e/step),s,np.mean(e<1e-13)))
print("candidate4 dyadic-scale matches",sorted(scores)[:8])
