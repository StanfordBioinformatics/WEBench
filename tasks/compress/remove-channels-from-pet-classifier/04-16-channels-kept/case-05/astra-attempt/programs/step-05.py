# WHY: Repeat weight-tensor factorization with an outgoing-weight metric derived from fixed fc2.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,'/work')
import numpy as np
from scipy.linalg import eigh, solve
from weight_factor import WeightFactorization, spherical_centers
S=np.load('/work/source_weights.npz')
G=np.load('/work/factor_geometry.npz')
N=G['N']; V=G['V']
B=S['fc2_w'].astype(float)
B=B-B.mean(0,keepdims=True)
Q=B.T@B+np.diag(np.sum(B**2,axis=0))
ev,U=eigh(Q)
Qh=(U*np.sqrt(ev))@U.T
Vw=Qh@V
np.savez('/work/output_metric.npz',Q=Q,Qh=Qh)
obj=WeightFactorization(N,Vw)
rng=np.random.default_rng(718)
_,_,dirs=np.linalg.svd(Vw@N,full_matrices=False)
results=[]
for run in range(10):
    if run==0:
        D=np.load('/work/factor_best.npz')['D']
    elif run==1:
        D=np.vstack((dirs[:8],-dirs[:8]))+.05*rng.normal(size=(16,128))
    else:
        D=spherical_centers(N,Vw,rng)
    val,D,Ew,res=obj.optimize(D)
    Kc=obj.kernel(N@D.T)
    Ks=obj.kernel(D@D.T)+obj.ridge*np.eye(16)
    E=solve(Ks,(V@Kc).T,assume_a='pos').T
    path=f'/work/weighted_factor_{run}.npz'
    np.savez(path,D=D,E=E,Ew=Ew,value=val)
    results.append((val,path))
    print("run",run,"relative objective",val/obj.target,"iterations",res.nit,flush=True)
best=min(results)
Z=np.load(best[1])
np.savez('/work/weighted_factor_best.npz',**dict(Z))
print("best",best)
print("weighted per-order errors",obj.errors(Z['D'],Z['Ew']))
plain=WeightFactorization(N,V)
print("unweighted per-order errors",plain.errors(Z['D'],Z['E']))
print("student direction cosines off-diagonal percentiles",
      np.percentile((Z['D']@Z['D'].T)[np.triu_indices(16,1)],[0,10,25,50,75,90,100]))
print("mean source normalized threshold",np.mean(G['beta']/G['gam']))
