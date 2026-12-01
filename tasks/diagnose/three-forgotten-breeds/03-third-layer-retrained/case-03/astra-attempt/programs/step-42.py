# WHY: Estimate a stationary covariance model from weight-derived folded-BN equations, not network evaluations.
import numpy as np
from scipy.optimize import lsq_linear, brentq, minimize
from scipy.special import ndtr
w=np.load("/work/weights.npz")
K1=w["conv1_w"]; flat=K1.reshape(32,3,15)
B1=K1.sum((2,3)); B2=w["conv2_w"].sum((2,3))
pixelmean=np.linalg.lstsq(B1,-w["conv1_b"],rcond=None)[0]
beta1=w["conv1_b"]+B1@pixelmean
mu1=lsq_linear(np.vstack([B2,.1*np.eye(32)]),
              np.r_[-w["conv2_b"],np.full(32,.03)],bounds=(.01,4.)).x
def positive_mean(m,s):
    t=m/s
    return s*np.exp(-t*t/2)/np.sqrt(2*np.pi)+m*ndtr(t)
sd1=[]
for m,targ in zip(beta1,mu1):
    targ=max(targ,max(m,0)+.001)
    sd1.append(brentq(lambda s:positive_mean(m,s)-targ,1e-5,10.))
sd1=np.array(sd1)
fc=np.array([(y,x) for y in range(3) for x in range(5)])
lengths=[.1,.5,1.,2.,4.,8.,16.]
colors=[np.ones((3,3))]+[np.diag(np.eye(3)[i]) for i in range(3)]
columns=[]; descriptors=[]
for ell in lengths:
 for ci,C in enumerate(colors):
    delta=fc[:,None,:]-fc[None,:,:]
    P=np.exp(-np.sum(delta*delta,axis=2)/(2*ell*ell))
    V=np.einsum("aci,cd,ij,adj->a",flat,C,P,flat,optimize=True)
    columns.append(V); descriptors.append((ell,ci))
H=np.array(columns).T
target=sd1**2
scale=np.maximum(target,.05)
Hs=H/scale[:,None]; ts=target/scale
Vpix=np.array([np.diag(colors[ci]) for ell,ci in descriptors]).T
def fun(c): return np.mean((Hs@c-ts)**2)+.0005*np.sum(c*c)
def jac(c): return 2*Hs.T@(Hs@c-ts)/32+.001*c
res=minimize(fun,np.full(len(descriptors),.03),jac=jac,bounds=[(0,None)]*len(descriptors),
             constraints=[{"type":"ineq","fun":lambda c:4-Vpix@c,"jac":lambda c:-Vpix}],
             method="SLSQP",options={"maxiter":2000,"ftol":1e-12})
coeff=res.x
print("pixel mean estimate",np.round(pixelmean,3))
print("conv1 BN-shift residual RMS",np.sqrt(np.mean(beta1**2)))
print("inferred pre-rectifier scale range",np.round([sd1.min(),sd1.mean(),sd1.max()],3))
print("covariance solve",res.success,res.message,"relative RMS",np.sqrt(np.mean((Hs@coeff-ts)**2)))
print("pixel variance",np.round(Vpix@coeff,3))
for desc,c in zip(descriptors,coeff):
    if c>.01: print(desc,round(float(c),4))
np.savez("/work/covariance_from_offsets.npz",coeff=coeff,descriptors=np.array(descriptors),
         mu1=mu1,beta1=beta1,sd1=sd1,pixelmean=pixelmean)
