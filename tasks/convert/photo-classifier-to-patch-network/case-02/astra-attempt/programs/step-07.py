# WHY: Compute a stationary, weight-derived covariance metric analytically; no image or specific input is evaluated.
import numpy as np, sys
sys.path.insert(0,"/work")
from weight_design import spatial_cov,rcov,rstats
w=np.load("/work/source_weights.npz"); c=np.load("/work/weight_calibration.npz")
f=dict(np.load("/work/local_front.npz")); paths=np.load("/work/collapse_paths.npz")
patch=np.array([(r,s) for r in range(8) for s in range(8)])
E=f["E"];M=f["M"]
Covg=np.zeros((128,128)); Cu0=None
for dr in range(-7,8):
    for dc in range(-7,8):
        S=spatial_cov(patch,patch+np.array([8*dr,8*dc]),c)
        C1=rcov(E@S@E.T,f["betaE"],f["sigE"],dr==0 and dc==0)
        C2=rcov(M@C1@M.T,f["betaM"],f["sigM"],dr==0 and dc==0)
        Covg+=(8-abs(dr))*(8-abs(dc))*C2/4096
        if dr==0 and dc==0:Cu0=C2
Covg=(Covg+Covg.T)/2
ev,Q=np.linalg.eigh(Covg);Covg=(Q*np.maximum(ev,1e-9))@Q.T
# Retain a small isotropic-in-local-feature-metric component for unmodelled long-range correlations.
metricg=Covg+0.05*Cu0
Cdecoded=f["decode"]@metricg@f["decode"].T
C6pre=paths["H6"]@Cdecoded@paths["H6"].T
print("pooled local-unit standard deviation quantiles:",np.quantile(np.sqrt(np.diag(Covg)),[0,.25,.5,.75,1]))
print("decoded conv2 mean standard deviation quantiles:",np.quantile(np.sqrt(np.diag(Cdecoded)),[0,.25,.5,.75,1]))
print("composed pre-conv6 standard deviation quantiles:",np.quantile(np.sqrt(np.diag(C6pre)),[0,.25,.5,.75,1]))
s=np.linalg.eigvalsh(Cdecoded)[::-1]
print("decoded metric rank-8 fraction:",s[:8].sum()/s.sum())
np.savez("/work/global_metric.npz",Covg=Covg,Cu0=Cu0,metricg=metricg,Cdecoded=Cdecoded,C6pre=C6pre)
