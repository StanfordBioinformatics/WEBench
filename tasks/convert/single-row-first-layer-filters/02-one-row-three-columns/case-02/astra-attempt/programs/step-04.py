# WHY: Fit a low-dimensional coefficient metric to weight-norm balance, then
# inspect a DC-preserving support projection. The fitted targets are weight norms.
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import least_squares
z=np.load("/work/original_weights.npz")
w=z["conv1_w"]; v=z["conv2_w"]
A=w.reshape(32,45)
pos=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]],float)
tar=np.array([(0,x) for x in [-1,0,1]],float)
dp=cdist(pos,pos,"sqeuclidean")
target=np.sqrt((v*v).sum(axis=(0,2,3)))
def metric(params):
    lmin,rho,scale=params
    ls=lmin*2.**np.arange(6)
    C=.1+.9*np.exp(-dp[:,:,None]/(2*ls**2)).mean(axis=2)
    rgb=rho*np.ones((3,3))+(1-rho)*np.eye(3)
    e=np.einsum("oi,ij,oj->o",A,np.kron(rgb,C),A)
    return np.sqrt(e),C,rgb
def residual(params):
    norms,_,_=metric(params)
    return np.r_[np.log(norms/(params[2]*target)),
                 .7*np.log(params[0]/1.0), .7*(params[1]-.93)/.07]
r=least_squares(residual,[1.,.93,1.],bounds=([.6,.8,.3],[1.6,.99,3.]),
                loss="soft_l1",f_scale=.15,xtol=1e-12,ftol=1e-12,gtol=1e-12)
norms,C,rgb=metric(r.x)
print("weight-balance diagnostic: lmin, RGB common fraction, scale =",r.x)
print("norm-ratio residuals",np.round(norms/(r.x[2]*target),3))
print("correlation of log first-layer metric norm and log conv2 column norm",
      np.corrcoef(np.log(norms),np.log(target))[0,1])
# Inspect ordinary-kriging projection with the stated, unadjusted round-number prior.
lmin=1.; rho=.93; ls=lmin*2.**np.arange(6)
def cov(a,b):
    dd=cdist(a,b,"sqeuclidean")
    return .1+.9*np.exp(-dd[:,:,None]/(2*ls**2)).mean(axis=2)
C=cov(pos,pos); D=cov(tar,tar); T=cov(pos,tar)
rgb=rho*np.ones((3,3))+(1-rho)*np.eye(3)
t=np.linalg.solve(D,np.ones(3)); t=t/t.sum()
P=np.linalg.solve(D,T.T).T
P+=(1-P.sum(axis=1))[:,None]*t[None,:]
K=w.reshape(32,3,15)@P
dc=w.sum(axis=(2,3))
base=dc[:,:,None]*t[None,None,:]
detail=K-base
q=np.kron(rgb,C); d=np.kron(rgb,D)
energy=lambda x,m: np.einsum("oi,ij,oj->o",x.reshape(32,-1),m,x.reshape(32,-1))
e0=energy(w,q); eb=energy(base,d); ed=energy(detail,d)
gain=np.sqrt(np.maximum(e0-eb,0)/np.maximum(ed,1e-15))
gain=np.maximum(1.,np.minimum(2.,gain))
K1=base+gain[:,None,None]*detail
e1=energy(K1,d)
print("DC-preserving projection matrix:\n",np.round(P,4))
print("DC base weights",t)
print("filter: source norm, projected norm, DC-base norm, detail gain, restored norm")
for i in range(32):
    print(i,*np.round([np.sqrt(e0[i]),np.sqrt(eb[i]+ed[i]),np.sqrt(eb[i]),gain[i],np.sqrt(e1[i])],4))
print("maximum RGB-sum error",np.max(np.abs(K1.sum(axis=-1)-dc)))
np.savez("/work/dc_projection_analysis.npz",C=C,D=D,T=T,P=P,rgb=rgb,
         projected=K,restored=K1,base=base,detail=detail,source_energy=e0,
         restored_energy=e1,gain=gain,dc=dc,diagnostic_params=r.x)
