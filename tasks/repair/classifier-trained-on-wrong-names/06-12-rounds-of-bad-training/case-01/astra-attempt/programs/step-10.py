# WHY: Estimate a heteroscedastic corruption model from weight-tensor residuals only.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]; B=np.c_[W["fc2_w"],W["fc2_b"]]
D=np.load("/work/weight_directions.npz"); c=D["c"]
big=np.argsort(c[:128])[:4]; rest=np.setdiff1d(np.arange(128),big)
X=A[:,:128]-A[:,:128].mean(1,keepdims=True)
u,s,v=np.linalg.svd(X,full_matrices=False); basis=u[:,:12]
F=np.c_[basis,c[:128]]
C=np.eye(12)-np.ones((12,12))/12
Y=(C@B[:,:128]).T
coef=np.linalg.lstsq(F[rest],Y[rest],rcond=None)[0]
pred=F@coef
inv=np.linalg.inv(F[rest].T@F[rest])
lev=np.sum((F[rest]@inv)*F[rest],axis=1)
res=Y-pred
res[rest]/=(1-lev[:,None])
mse=np.sum(res**2,axis=1)/11
cc=c[:128]**2
def obj(z):
    base,extra=np.exp(z)
    var=base+extra*cc
    return np.sum(np.log(var)+mse/var)
opt=minimize(obj,np.log([.0035,.1]),method="BFGS")
base,extra=np.exp(opt.x)
print("Weight-only variance fit: base variance",base,"extra coefficient",extra,"optimizer success",opt.success)
print("Initialization variance reference",1/(3*128))
print("Binned residual statistics (mean c^2, residual variance, count)")
for lo,hi in [(0,.03),(.03,.06),(.06,.1),(.1,.16),(.16,.3),(.3,1)]:
    ix=(np.abs(c[:128])>=lo)&(np.abs(c[:128])<hi)
    print(lo,hi,cc[ix].mean() if ix.any() else None,mse[ix].mean() if ix.any() else None,int(ix.sum()))
keep=base/(base+extra*cc)
print("Residual retention quantiles",np.quantile(keep,[0,.1,.25,.5,.75,.9,1]))
print("Most suppressed coordinate retention")
for i in np.argsort(c[:128])[:16]:
    print(i,c[i],mse[i],keep[i])
# Construct a smooth, weight-only factor estimate using these variances.
weight=1/(base+extra*cc)
coefw=np.linalg.solve(F.T@(weight[:,None]*F),F.T@(weight[:,None]*B[:,:128].T))
alpha=coefw[-1]
signal=(basis@coefw[:-1]).T
Q=B-alpha[:,None]*c
R=Q.copy()
R[:,:128]=signal+keep[None,:]*(Q[:,:128]-signal)
print("Weighted suppression coefficients",alpha)
print("Reconstructed row means",R[:,:128].mean(1))
print("Reconstructed row norms",np.linalg.norm(R[:,:128],axis=1))
print("Reconstructed target common norm",np.linalg.norm(R[[3,4,5],:128].mean(0)))
np.savez("/work/smooth_weight_reconstruction.npz",B=R,alpha=alpha,signal=signal,keep=keep,base=base,extra=extra)
