# WHY: Build weight-derived covariance metrics and compare them with stored BN variance arrays.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
V=np.load("/work/weights.npz"); Z=np.load("/work/folded.npz")
A=Z["A"]; b=Z["b"]; F=Z["F"]
g5=V["bn5_gamma"].astype(float); t5=V["bn5_beta"].astype(float)/g5
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
mu5=g5*(phi+t5*ndtr(t5))
second5=g5*g5*((1+t5*t5)*ndtr(t5)+t5*phi)
var5=second5-mu5*mu5
K5=V["conv5_w"].astype(float).reshape(128,-1)
K5/=np.linalg.norm(K5,axis=1,keepdims=True)
R5=np.clip(K5@K5.T,-1,1)
C5=np.zeros((128,128))
for n in range(1,17):
    c=g5*ndtr(t5) if n==1 else g5*phi*eval_hermitenorm(n-2,-t5)/factorial(n)
    C5+=factorial(n)*np.outer(c,c)*(R5**n)
C5+=np.diag(np.maximum(0,var5-np.diag(C5)))
offset=np.arange(-3,4)
valid=np.array([[max(0,8-max(0,int(r),int(s))-max(0,-int(r),-int(s)))/8
                 for s in offset] for r in offset])
mask=np.array([[0<=y+int(r)<8 for r in offset] for y in range(8)],float)
Ac=A.reshape(128,128,7)
# Padding introduces spatial variation in means, determined algebraically by kernels and mu5.
spatial_mean=np.einsum("icr,c,yr->iy",Ac,mu5,mask)
padcov=np.cov(spatial_mean,bias=True)
gamma6=V["bn6_gamma"].astype(float)
for rho in [0,.25,.5,.65,.75,.85,.95,1.0]:
    temporal=valid*rho**np.abs(offset[:,None]-offset[None,:])
    cov=np.einsum("icr,cd,rs,jds->ij",Ac,C5,temporal,Ac,optimize=True)+padcov
    ratio=np.diag(cov)/(gamma6**2)
    print("rho",rho,"variance ratio percentiles",np.round(np.percentile(ratio,[0,25,50,75,100]),3),
          "log-ratio RMS",np.sqrt(np.mean(np.log(ratio)**2)))
print("BN5 moment ranges",np.percentile(mu5,[0,50,100]),np.percentile(var5,[0,50,100]))
print("stored-vs-derived conv6 mean RMS",np.sqrt(np.mean((spatial_mean.mean(axis=1)+b-V["bn6_beta"])**2)))
print("padding variance fraction",np.mean(np.diag(padcov)/gamma6**2))
np.savez("/work/metric_parts.npz",C5=C5,mu5=mu5,var5=var5,padcov=padcov,valid=valid)
