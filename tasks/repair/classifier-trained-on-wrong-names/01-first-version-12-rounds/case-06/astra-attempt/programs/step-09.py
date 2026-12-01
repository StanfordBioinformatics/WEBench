# WHY: Estimate a clean output contrast under a nonnegative-drift weight model, without examples or network evaluations.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.load("/work/conservative_design.npz")["A"][:,:128]
B=np.asarray(W["fc2_w"])
S=np.array([0,1,2,4,5,7,8,9,11]); T=np.array([3,6,10])
G=[np.array([0,1,11]),np.array([5,7,9]),np.array([2,4,8])]
d=B[T].mean(0)-B[S].mean(0)
D=np.vstack([B[g]-B[g].mean(0) for g in G])
u,s,_=np.linalg.svd(A,full_matrices=False)
r=11
L=u[:,:r]
Dpar=D@L
noise=(2/3)*np.linalg.norm(D-Dpar@L.T)/np.sqrt(6*(128-r))
tau=(2/3)*np.linalg.norm(Dpar)/np.sqrt(6*r)
scale=max(d.mean(),noise)
threshold=noise**2/scale
def obj(theta):
    resid=d-L@theta
    corruption=np.maximum(resid-threshold,0)
    error=resid-corruption
    val=.5*np.sum(error**2)/noise**2+corruption.sum()/scale+.5*np.sum(theta**2)/tau**2
    grad=-L.T@error/noise**2+theta/tau**2
    return val,grad
res=minimize(obj,np.zeros(r),jac=True,method="BFGS",options={"gtol":1e-8,"maxiter":1000})
keep=L@res.x
print("prior noise, latent coefficient sd, corruption scale",noise,tau,scale)
print("optimizer:",res.success,res.message,"gradient norm",np.linalg.norm(res.jac))
print("retained contrast norm, composition norm, sum",np.linalg.norm(keep),np.linalg.norm(keep@A),keep.sum())
print("retained contrast quantiles",np.quantile(keep,[0,.1,.25,.5,.75,.9,1]))
print("remaining drift quantiles",np.quantile(d-keep,[0,.1,.25,.5,.75,.9,1]))
print("cosines with d, target mean, source mean",
      [keep@v/(np.linalg.norm(keep)*np.linalg.norm(v)) for v in [d,B[T].mean(0),B[S].mean(0)]])
print("spectral coefficients",res.x)
print("source within-group contrast correlation",
      np.round(keep@D.T/(np.linalg.norm(keep)*np.linalg.norm(D,axis=1)),3))
np.savez("/work/monotone_contrast.npz",keep=keep,noise=noise,tau=tau,scale=scale)
