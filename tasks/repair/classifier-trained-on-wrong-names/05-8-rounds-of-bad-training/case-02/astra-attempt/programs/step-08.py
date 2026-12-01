# WHY: Compare analytic, weight-only models of fc1 drift under SGD-like and Adam-like preconditioning.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
D=np.load("/work/source_head.npz"); A,a,B,b=[D[k] for k in ("A","a","B","b")]
R=np.load("/work/repair_geometry.npz"); Bn=R["Bn"]; u=R["contrast"]; K=R["K"]
M=np.asarray(W["mislabel_matrix"])
L=(M-np.eye(12))@Bn
rms=np.sqrt(np.mean(L**2,axis=0))
s=A.sum(1)
print("Label-change RMS extrema:",np.quantile(rms,[0,.1,.5,.9,1]))
dirs={
    "unpreconditioned":u,
    "RMS inverse sqrt":u/np.sqrt(rms),
    "RMS inverse":u/rms,
    "regularized RMS inverse":u/np.sqrt(rms**2+np.median(rms)**2),
}
for name,v in dirs.items():
    v=v-v.mean()
    v=v/np.linalg.norm(v)
    coeff=(u@s)/(u@v)
    corr=np.corrcoef(v,s)[0,1]
    residual=s-coeff*v
    print("\n",name)
    print("cosine with original contrast:",v@u/np.linalg.norm(u))
    print("correlation with fc1 row sums:",corr)
    print("rank-one full edit norm:",abs(coeff)/np.sqrt(128))
    print("row-sum residual std:",residual.std())
    print("three-group alignments after correction:",K@Bn@residual)
    print("fc1 bias correction norm:",abs((u@a)/(u@v)))
print("common residual contrast:",u)
