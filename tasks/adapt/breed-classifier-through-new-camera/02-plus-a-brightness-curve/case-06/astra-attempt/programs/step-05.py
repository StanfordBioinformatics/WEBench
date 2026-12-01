# WHY: Optimize a metric using only convolution weight quadratic forms, to estimate a scale for analytic camera curvature correction.
import numpy as np
from scipy.optimize import minimize_scalar
D=np.load("/work/source_arrays.npz")
w=D["conv1_w"].reshape(32,3,15)
rr,cc=np.meshgrid(np.arange(3),np.arange(5),indexing="ij")
pos=np.column_stack([rr.ravel(),cc.ravel()])
dist=np.linalg.norm(pos[:,None]-pos[None,:],axis=-1)
pairs=[(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
def metric_fit(rho):
    R=rho**dist
    Q=np.einsum("nci,ij,ndj->ncd",w,R,w)
    X=np.column_stack([Q[:,i,j]*(1 if i==j else 2) for i,j in pairs])
    c=np.linalg.lstsq(X,np.ones(32),rcond=None)[0]
    C=np.zeros((3,3))
    for v,(i,j) in zip(c,pairs): C[i,j]=C[j,i]=v
    residual=X@c-1
    return float(residual@residual),C,residual
opt=minimize_scalar(lambda r:metric_fit(r)[0],bounds=(.05,.9995),method="bounded")
err,C,res=metric_fit(opt.x)
print("rho:",opt.x,"metric residual RMS:",np.sqrt(err/32))
print("Standardized color covariance metric:\n",C)
print("Metric eigenvalues:",np.linalg.eigvalsh(C))
print("Pixel-scale standard deviations:",np.sqrt(np.maximum(np.diag(C),0))*.25)
print("Correlation:\n",C/np.sqrt(np.outer(np.diag(C),np.diag(C))))
print("Squared metric filter norms:\n",1+res)
for rho in (.8,.9,.95,.98,.99):
    e,c,_=metric_fit(rho)
    print("rho",rho,"RMS",np.sqrt(e/32),"eigenvalues",np.linalg.eigvalsh(c))
dc=D["conv1_w"].sum(axis=(2,3))
fit=np.linalg.lstsq(np.column_stack([-dc,np.ones(32)]),D["conv1_b"],rcond=None)[0]
mu=.5+.25*fit[:3]
M=D["cam_gain"][0]*D["cam_mix"]
gam=D["cam_gamma"]
u0=.5+M@(mu-.5)
V=np.diag(M@(C/16)@M.T)
fp=gam*(2*u0)**(gam-1)
fpp=2*gam*(gam-1)*(2*u0)**(gam-2)
fppp=4*gam*(gam-1)*(gam-2)*(2*u0)**(gam-3)
print("u reference:",u0)
print("u variance metric:",V)
print("Second order mean shift y:",.5*fpp*V)
print("Third order derivative correction:",.5*fppp*V)
np.savez("/work/weight_metric.npz",mu=mu,cov=C/16,rho=opt.x,residual=res)
