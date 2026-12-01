# WHY: Estimate nonnegative shared fc2 drift by empirical Bayes on weight coefficients, with noise estimated from surviving within-group weight contrasts.
import numpy as np
from scipy.special import logsumexp
z=np.load("/work/heads.npz"); A,a,B,b=[z[k] for k in ("A","a","B","b")]
groups=[[0,1,3,11],[2,8,10,4],[5,6,7,9]]
S=np.array([0,1,2,3,5,6,7,8,10]); T=np.array([4,9,11])
X=np.c_[B,b]; d=X[T].mean(0)-X[S].mean(0)
R=np.concatenate([X[g[:3]]-X[g[:3]].mean(0) for g in groups])
v=np.sum(R**2,axis=0)/6
# Shrink coordinate-specific noise variances toward the common weight variance.
sigma2=(4/9)*(0.5*v+0.5*np.mean(v[:-1]))
grid=np.r_[0.,np.linspace(.0025,.4,160)]
logL=-.5*((d[:,None]-grid[None,:])**2/sigma2[:,None]+np.log(2*np.pi*sigma2[:,None]))
mix=np.exp(-grid/.06);mix/=mix.sum()
for _ in range(1500):
    resp=logL+np.log(np.maximum(mix,1e-300))
    resp=np.exp(resp-logsumexp(resp,axis=1)[:,None])
    new=resp.mean(0)
    if np.max(np.abs(new-mix))<1e-9: break
    mix=new
s=resp@grid
var_s=resp@(grid**2)-s*s
d0=d-s
np.savez("/work/drift_model.npz",s=s,d0=d0,sigma2=sigma2,grid=grid,mix=mix,var_s=var_s)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("noise standard deviation mean",np.mean(np.sqrt(sigma2)))
print("drift prior mean,std",mix@grid,np.sqrt(mix@(grid**2)-(mix@grid)**2))
print("largest mixture atoms",np.c_[grid[np.argsort(mix)[-12:]],mix[np.argsort(mix)[-12:]]])
print("d,estimated drift,residual quantiles\n",np.array([np.quantile(q,[0,.1,.25,.5,.75,.9,1]) for q in [d,s,d0]]))
print("posterior drift mean",s.mean(),"residual mean",d0.mean(),"residual norm",np.linalg.norm(d0))
print("residual-vs-fc1 rowmean correlation",np.corrcoef(d0[:-1],A.mean(1))[0,1])
status=np.zeros(12);status[T]=.75;status[S]=-.25
Xnew=X-np.outer(status,s)
print("new B per-row mean/std/norm/bias\n",np.c_[Xnew[:,:128].mean(1),Xnew[:,:128].std(1),np.linalg.norm(Xnew[:,:128],axis=1),Xnew[:,-1]])
print("centered row norms",np.linalg.norm(Xnew-Xnew.mean(0),axis=1))
print("target-source contrast residual gram")
D=np.stack([Xnew[g[3]]-Xnew[g[:3]].mean(0) for g in groups]);print(D@D.T)
print("posterior d0 vs fc1 rowmean regression coefficient",
      np.cov(d0[:-1],A.mean(1),ddof=0)[0,1]/np.var(d0[:-1]))
print("coordinates with largest shifts [id,d,s,d0,Amean,t,m]")
idx=np.argsort(s[:-1])[-20:]
print(np.c_[idx,d[idx],s[idx],d0[idx],A.mean(1)[idx],B[T].mean(0)[idx],B[S].mean(0)[idx]])
