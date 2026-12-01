# WHY: Bootstrap weight-coordinate alignments to assess whether the inferred group contrasts depend on a few hidden units.
import numpy as np
from scipy.linalg import helmert
u=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
m=u.mean(1)
H=helmert(4,full=False)
D=np.column_stack([np.ones(128)]+[(H@v[g]).T for g in groups])
coef=np.linalg.lstsq(D,m,rcond=None)[0]
effects=np.vstack([coef[1+3*k:4+3*k]@H for k in range(3)])
print("Group-centered output-row alignment effects:")
for g,e in zip(groups,effects):
    print(g, np.round(e,6))
rng=np.random.default_rng(20260717)
reps=3000
boot=np.empty((reps,3,4))
for z in range(reps):
    ix=rng.integers(0,128,128)
    c=np.linalg.lstsq(D[ix],m[ix],rcond=None)[0]
    boot[z]=np.vstack([c[1+3*k:4+3*k]@H for k in range(3)])
print("Coordinate-bootstrap 5%,50%,95% for effects (not a guarantee of the diagnosis):")
for k,g in enumerate(groups):
    print(g, np.round(np.quantile(boot[:,k,:],[.05,.5,.95],axis=0).T,6))
    print("frequency of largest effect by unit:",[(g[t],float(np.mean(np.argmax(boot[:,k,:],axis=1)==t))) for t in range(4)])
print("Fit R2:",1-np.mean((m-D@coef)**2)/np.var(m))
np.savez("/work/weight_alignment_summary.npz",effects=effects,intervals=np.quantile(boot,[.05,.5,.95],axis=0))
