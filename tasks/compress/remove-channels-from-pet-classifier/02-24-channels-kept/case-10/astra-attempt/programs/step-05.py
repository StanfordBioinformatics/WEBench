# WHY: Calibrate an analytic spatial covariance metric from supplied weight/BN arrays.
import numpy as np
from scipy.optimize import minimize
D=np.load('/work/source_weights.npz')
G=np.load('/work/geometry_base.npz')
V=D['conv6_w'].astype(float)[...,0]
mu=G['mu5']
C=G['C5']
valid=np.array([[float(0<=r+k-3<8) for k in range(7)] for r in range(8)])
M=np.einsum('ick,rk->ric',V,valid)
mean_design=M.mean(0)
target=D['bn6_mean']-D['conv6_b']
pred=mean_design@mu
scale=float(pred@target/(pred@pred))
print('BN6 mean scalar calibration',scale,'RMSE',np.sqrt(np.mean((scale*pred-target)**2)))
# A regularized weight-equation solve: retain the BN5-derived mean as a prior.
prior=scale*mu
reg=4.0
mu_fit=np.linalg.solve(mean_design.T@mean_design+reg*np.eye(128),
                     mean_design.T@target+reg*prior)
print('mean prior/fitted RMSE',np.sqrt(np.mean((mean_design@prior-target)**2)),
      np.sqrt(np.mean((mean_design@mu_fit-target)**2)))
print('fitted channel mean range',mu_fit.min(),mu_fit.max())
posmean=np.einsum('ric,c->ri',M,mu_fit)
vmean=np.var(posmean,axis=0)
observed=D['bn6_var'].astype(float)
print('variance fraction from spatial mean changes',np.quantile(vmean/observed,[0,.25,.5,.75,1]))
# Fit only two scalar covariance parameters to the supplied BN variances.
tapgrams=np.einsum('ick,cd,jdq->ikjq',V,C,V,optimize=True)
diaggrams=np.einsum('ik iq->ikq',tapgrams) if False else tapgrams[np.arange(128),:,np.arange(128),:]
mask=valid.T@valid/8
dist=np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
def objective(z,show=False):
    rho,logscale=z
    S=rho**dist*mask
    pv=np.einsum('ikq,kq->i',diaggrams,S)*np.exp(logscale)+vmean
    err=np.log(np.maximum(pv,1e-10)/observed)
    loss=np.mean(err*err)+.025*logscale**2+.003*((rho-.5)/.5)**2
    if show: return pv,err
    return loss
res=minimize(objective,[.5,0.],bounds=[(.02,.95),(-1.,1.)],method='L-BFGS-B')
pv,err=objective(res.x,True)
print('covariance fit rho_y,scale',res.x[0],np.exp(res.x[1]),
      'relative-log RMSE',np.sqrt(np.mean(err*err)))
# Estimate horizontal correlation length from conv5 filter autocorrelations.
V5=D['conv5_w'].astype(float)[:,:,0,:]
rho=float(res.x[0])
corrs=[]
for dx in range(8):
    S=rho**np.abs(dx+np.arange(7)[None,:]-np.arange(7)[:,None])
    corrs.append(np.einsum('ick,kq,icq->i',V5,S,V5,optimize=True))
corrs=np.array(corrs)/np.array(corrs)[0]
print('conv5 linear horizontal autocorrelation',np.round(np.median(corrs,axis=1),3))
np.savez('/work/spatial_metric.npz',rho_y=rho,covscale=np.exp(res.x[1]),
         mu5=mu_fit,C5=C,posmean6=posmean,vmean6=vmean)
