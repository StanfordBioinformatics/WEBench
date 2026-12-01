# WHY: Derive camera-only response moments and a weight-space inverse of blur, colour mixing, and noise.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm, ndtr
from scipy.stats import beta
from scipy.signal import convolve2d
D=np.load("/work/source_arrays.npz")
P=np.load("/work/kernel_prior_analysis.npz")
K=D["conv1_w"].reshape(32,45)
scales=P["scales"]; coeff=P["coefficients"]
L=np.ones((3,3))/3
Q=np.eye(3)-L
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
valid=(1-(xy[:,0]<0)/32)*(1-(xy[:,1]<0)/32)
dc=np.einsum("oci,i->oc",K.reshape(32,3,15),valid)
design=np.column_stack([dc,np.ones(32)])
mu=np.linalg.lstsq(design,-D["conv1_b"],rcond=None)[0][:3]
A=D["cam_gain"][0]*D["cam_mix"]
blur=np.outer(D["cam_blur"],D["cam_blur"])
blur2=convolve2d(blur,blur)
def cov_at(delta):
    r=np.linalg.norm(delta,axis=-1)
    l=np.exp(-r[...,None]/scales)@coeff[0]
    c=np.exp(-r[...,None]/scales)@coeff[1]
    return l[...,None,None]*L+c[...,None,None]*Q
def blurred_cov(delta,kernel):
    n=kernel.shape[0]//2
    out=np.zeros(delta.shape[:-1]+(3,3))
    for i in range(-n,n+1):
        for j in range(-n,n+1):
            out+=kernel[i+n,j+n]*cov_at(delta+np.array([i,j]))
    return out
delta=xy[:,None,:]-xy[None,:,:]
Cxx=cov_at(delta)
Cxb=blurred_cov(delta,blur)
Cbb=blurred_cov(delta,blur2)
Cb0=blurred_cov(np.zeros(2),blur2)
muz=A@mu
Cz0=A@Cb0@A.T
umean=.5+.25*muz
uvar=np.diag(Cz0)/16
rows=A.sum(axis=1)
lower=.5-.5*rows
bm=(umean-lower)/rows
bv=uvar/rows**2
concentration=bm*(1-bm)/bv-1
ba=bm*concentration
bb=(1-bm)*concentration
print("Inferred source RGB mean:",.5+.25*mu)
print("Unresponded camera mean, variance:",umean,uvar)
print("Bounded marginal beta parameters:",ba,bb)
gamma=D["cam_gamma"]
n0,n1=D["cam_noise"]
eh,wh=roots_hermitenorm(32); wh=wh/np.sqrt(2*np.pi)
ysmean=[]; slope=[]; nvar=[]; curvevar=[]
for c in range(3):
    t,w=roots_jacobi(160,bb[c]-1,ba[c]-1)
    w=w/w.sum()
    u=lower[c]+rows[c]*(t+1)/2
    z=4*(u-.5)
    nv=n0*n0+n1*n1*u
    noisy=np.clip(u[:,None]+np.sqrt(nv[:,None])*eh[None,:],0,1)
    yy=2*((2*noisy)**gamma[c]-1)
    cond=yy@wh
    mm=w@cond
    aa=(w@((z-muz[c])*(cond-mm)))/(16*uvar[c])
    nn=w@((yy*yy)@wh-cond**2)
    rr=w@(cond-mm-aa*(z-muz[c]))**2
    ysmean.append(mm); slope.append(aa); nvar.append(nn); curvevar.append(rr)
ysmean=np.array(ysmean); slope=np.array(slope)
nvar=np.array(nvar); curvevar=np.array(curvevar)
print("Response slopes:",slope)
print("Standardized camera means:",ysmean)
print("Sensor-noise variances after response:",nvar)
print("Response-curvature residual variances:",curvevar)
# Common-brightness coupling estimates the cross-colour curvature residual.
hg,hw=roots_hermitenorm(128); hw=hw/np.sqrt(2*np.pi)
prob=np.clip(ndtr(hg),1e-14,1-1e-14)
res=[]
for c in range(3):
    u=lower[c]+rows[c]*beta.ppf(prob,ba[c],bb[c])
    nv=n0*n0+n1*n1*u
    noisy=np.clip(u[:,None]+np.sqrt(nv[:,None])*eh[None,:],0,1)
    ey=(2*((2*noisy)**gamma[c]-1))@wh
    res.append(ey-ysmean[c]-slope[c]*(4*(u-.5)-muz[c]))
res=np.array(res)
Rcurve=(res*hw)@res.T
# The leading curvature term is quadratic, hence squared spatial correlation.
rho=np.einsum("ijcd,cd->ij",Cbb,L)/np.sum(Cb0*L)
J=np.diag(slope)@A
Cxy=np.einsum("ijcd,ed->ijce",Cxb,J)
Cyy=np.einsum("ac,ijcd,bd->ijab",J,Cbb,J)
Cyy+=rho[:,:,None,None]**2*Rcurve
Cyy+=np.eye(15)[:,:,None,None]*np.diag(nvar)
def matrix(T):
    return T.transpose(2,0,3,1).reshape(45,45)
Sx=matrix(Cxx); Sxy=matrix(Cxy); Sy=matrix(Cyy)
K0=np.linalg.solve(Sy,(K@Sxy).T).T
S=K@Sx@K.T
M=K0@Sy@K0.T
ratio=np.sqrt(np.diag(M)/np.diag(S))
print("Weight-space retained-norm ratios:",ratio)
print("Ratios min/median/max:",np.min(ratio),np.median(ratio),np.max(ratio))
print("Covariance conditions:",np.linalg.cond(Sx),np.linalg.cond(Sy),np.linalg.cond(S),np.linalg.cond(M))
print("Regularized kernel norms:",np.linalg.norm(K0,axis=1))
np.savez("/work/analytic_inverse.npz",K0=K0,Sx=Sx,Sxy=Sxy,Sy=Sy,S=S,M=M,
         mu=mu,ysmean=ysmean,J=J,Rcurve=Rcurve,nvar=nvar,valid=valid,
         slopes=slope,ratio=ratio,Cb0=Cb0)
