# WHY: Derive a positive-semidefinite filter metric from weight normalization constraints.
# This fits relationships among supplied weights and biases only.
import numpy as np
from scipy.optimize import nnls, brentq
from scipy.special import ndtr
z=np.load("/work/source_weights.npz"); c=np.load("/work/weight_centers.npz")
w=z["conv1_w"]; b=z["conv1_b"]; dc=w.sum((2,3))
# Ridge toward a common RGB center, with an independently fitted affine offset.
X=np.column_stack([dc, -np.ones(32)])
reg=np.zeros((3,4)); reg[:,:3]=np.eye(3)-np.ones((3,3))/3
sol=np.linalg.lstsq(np.vstack([X,2*reg]),np.r_[-b,np.zeros(3)],rcond=None)[0]
mu=sol[:3]; beta=b+dc@mu
print("RGB affine centers:",np.round(mu,4),"offset",round(float(sol[3]),4),
      "residual RMS",round(float(np.std(beta)),4))
def normal_scale(m, b):
    def eq(s):
        t=b/s
        return s*np.exp(-t*t/2)/np.sqrt(2*np.pi)+b*ndtr(t)-m
    return brentq(eq,1e-5,20)
sig=np.array([normal_scale(m,bb) for m,bb in zip(c["m1"],beta)])
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dist=np.linalg.norm(coords[:,None]-coords[None,:],axis=2)
L=np.ones((3,3))/3; H=np.eye(3)-L
bases=[]; labels=[]
for ell in [.35,.7,1.5,3.,6.,12.,10000.]:
    R=np.exp(-dist/ell)
    for col,n in [(L,"luma"),(H,"chroma")]:
        bases.append(np.kron(col,R)); labels.append((ell,n))
A=np.stack([np.einsum("ni,ij,nj->n",w.reshape(32,-1),C,w.reshape(32,-1)) for C in bases],axis=1)
coef=nnls(A/sig[:,None]**2,np.ones(32),maxiter=10000)[0]
C=sum(v*M for v,M in zip(coef,bases))
print("metric components:",[(labels[i],round(float(v),5)) for i,v in enumerate(coef) if v>1e-7])
print("norm-constraint ratio quantiles",np.round(np.quantile((A@coef)/sig**2,[0,.25,.5,.75,1]),3))
print("pixel channel variance",np.round(np.diag(C).reshape(3,15)[:,0],4))
np.savez("/work/input_geometry.npz",mu=mu,beta1=beta,sigma1=sig,
         covariance=C,coef=coef,lengths=np.array([.35,.7,1.5,3.,6.,12.,10000.]))
