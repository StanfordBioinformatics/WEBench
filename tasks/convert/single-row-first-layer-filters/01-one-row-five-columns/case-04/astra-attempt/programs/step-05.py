# WHY: Check a weight-derived covariance estimate and conv2's DC sensitivity using weights alone.
import numpy as np
from scipy.optimize import least_squares
w=np.asarray(W["conv1_w"]).reshape(32,3,15)
v=np.asarray(W["conv2_w"])
imp=np.sqrt(np.sum(v*v,axis=(0,2,3)))
li=np.log(imp)-np.log(imp).mean()
N=128
f=(np.arange(N)-N//2)*2*np.pi/N
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=(fx*fx+fy*fy).ravel()
lags=[(y,x) for y in range(3) for x in range(5)]
basis=np.array([(np.cos(y*fy)*np.cos(x*fx)).ravel() for y,x in lags])
pos=np.array([(y,x) for y in [-1,0,1] for x in range(-2,3)])
lookup=np.abs(pos[:,None,0]-pos[None,:,0])*5+np.abs(pos[:,None,1]-pos[None,:,1])
Q=np.empty((32,3,3,15))
for j in range(15):
    Q[:,:,:,j]=np.einsum("ocp,odq,pq->ocd",w,w,lookup==j)
rg=np.array([1.,-1.,0.])/np.sqrt(2)
by=np.array([1.,1.,-2.])/np.sqrt(6)
def calc(t):
    alpha,blur,amp,vg,vb,lq1,lq2,p=t
    s=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur*blur*r2)
    cv=basis@s/s.sum()
    lum=np.array([1.,np.exp(vg),np.exp(vb)])
    color=np.exp(amp)*(np.outer(lum,lum)+np.exp(lq1)*np.outer(rg,rg)+np.exp(lq2)*np.outer(by,by))
    q=np.einsum("ocdj,cd,j->o",Q,color,cv)
    return q,cv,color
def residual(t):
    q,_,_=calc(t)
    data=np.log(np.maximum(q,1e-12))-2*t[-1]*li
    # Weak, stated regularizers prevent extreme colour or scale estimates.
    prior=.15*np.array([t[3]/.08,t[4]/.12,(t[5]-t[6])/.8,(t[7]-.3)/.3,
                        (t[0]-2.8)/1.0,(t[1]-.4)/.6])
    return np.r_[data,prior]
t0=[3.3,.25,.35,0.,0.,np.log(.045),np.log(.045),.3]
fit=least_squares(residual,t0,bounds=([1.5,0.,-3.,-.3,-.4,-6.,-6.,0.],
                                    [4.5,1.5,3.,.3,.4,0.,0.,.9]),
                  max_nfev=400,ftol=1e-11,xtol=1e-11,gtol=1e-11)
q,cv,color=calc(fit.x)
C=cv[lookup]
idx=np.arange(5,10)
P=np.linalg.solve(C[np.ix_(idx,idx)],C[idx,:]).T
wp=np.einsum("ocp,pq->ocq",w,P)
qp=np.einsum("ocp,cd,pq,odq->o",wp,color,C[np.ix_(idx,idx)],wp)
print("Parameters [alpha, blur, log amplitude, log G/R, log B/R, log chroma variances, importance power]:")
print(np.round(fit.x,5))
print("Color covariance:\n",np.round(color,4))
print("C(1), C(2):",C[7,8],C[7,9])
print("Norm-alignment log residual RMS:",np.sqrt(np.mean(residual(fit.x)[:32]**2)))
print("Source kernel RMS:",np.round(np.sqrt(q),3))
print("Projected/source RMS:",np.round(np.sqrt(qp/q),3))
dc=v.sum(axis=(2,3))
dcfraction=np.sum(dc*dc,axis=0)/(15*np.sum(v*v,axis=(0,2,3)))
print("conv2 DC energy fraction per first-layer channel:",np.round(dcfraction,3))
print("DC energy fraction total:",np.sum(dc*dc)/(15*np.sum(v*v)))
np.savez("/work/refined_weight_prior.npz",spatial=C,color=color,projection=P,
         params=fit.x,source_quadratics=q,projected_quadratics=qp)
