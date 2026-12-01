# WHY: Derive camera moments and a finite-support regularized inverse entirely from camera equations and weight-space covariance metrics.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm
D=np.load("/work/original.npz")
P=np.load("/work/weight_prior.npz")
w=D["conv1_w"].reshape(32,45)
A=D["cam_gain"][0]*D["cam_mix"]
g=D["cam_gamma"]; blur=D["cam_blur"]; noise=D["cam_noise"]
dirs=P["directions"]; lengths=P["lengths"]; coef=P["coefficients"]

pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy=pos[:,None,0]-pos[None,:,0]
dx=pos[:,None,1]-pos[None,:,1]
b2=np.convolve(blur,blur)
def smooth_gaussian(d,ell,taps):
    offsets=np.arange(len(taps))-(len(taps)-1)//2
    return np.sum(taps*np.exp(-(np.asarray(d)[...,None]+offsets)**2/(2*ell**2)),axis=-1)
Rpp=np.zeros((45,45)); Rpb=Rpp.copy(); Rbb=Rpp.copy(); Cbb0=np.zeros((3,3))
for ci,v in enumerate(dirs):
    for li,ell in enumerate(lengths):
        Q=coef[ci,li]*np.outer(v,v)
        if not np.any(Q): continue
        kp=np.exp(-(dy**2+dx**2)/(2*ell**2))
        kpb=smooth_gaussian(dy,ell,blur)*smooth_gaussian(dx,ell,blur)
        kbb=smooth_gaussian(dy,ell,b2)*smooth_gaussian(dx,ell,b2)
        Rpp+=np.kron(Q,kp); Rpb+=np.kron(Q,kpb); Rbb+=np.kron(Q,kbb)
        Cbb0+=Q*smooth_gaussian(0.,ell,b2)**2

valid=np.outer([31/32,1,1],[31/32,31/32,1,1,31/32])
dc=np.einsum("ocij,ij->oc",D["conv1_w"],valid)
mean_beta=np.linalg.lstsq(np.column_stack([-dc,np.ones(32)]),D["conv1_b"],rcond=None)[0]
mx=mean_beta[:3]
mu=.5+A@mx/4
Cu0=A@Cbb0@A.T/16
su=np.diag(Cu0)
lo=.5-.5*A.sum(1); hi=.5+.5*A.sum(1)
slopes=[]; means=[]; residuals=[]; noises=[]; shapes=[]
he,hw=roots_hermitenorm(48); hw/=np.sqrt(2*np.pi)
for c in range(3):
    m=(mu[c]-lo[c])/(hi[c]-lo[c])
    v=su[c]/(hi[c]-lo[c])**2
    concentration=m*(1-m)/v-1
    aa=m*concentration; bb=(1-m)*concentration
    shapes.append((aa,bb))
    z,q=roots_jacobi(192,bb-1,aa-1); q/=q.sum()
    u=lo[c]+(hi[c]-lo[c])*(z+1)/2
    sensor=np.clip(u[:,None]+np.sqrt(noise[0]**2+noise[1]**2*u[:,None])*he,0,1)
    response=.5*(2*sensor)**g[c]
    fy=response@hw
    ny=(response**2)@hw-fy**2
    my=q@fy
    a=q@((u-mu[c])*(fy-my))/su[c]
    rr=q@(fy-my-a*(u-mu[c]))**2
    means.append(my); slopes.append(a); residuals.append(rr); noises.append(q@ny)
means=np.array(means); slopes=np.array(slopes)
residuals=np.array(residuals); noises=np.array(noises)
L=np.diag(slopes)@A
T=np.kron(L,np.eye(15))
Rcam_linear=T@Rbb@T.T
# Concave response residual modeled by a positive quadratic correlation kernel.
Tu=np.kron(A/4,np.eye(15))
Ruu=Tu@Rbb@Tu.T
diag_u=np.repeat(su,15)
corr=Ruu/np.sqrt(diag_u[:,None]*diag_u[None,:])
rsd=np.repeat(4*np.sqrt(residuals),15)
Rnonlin=np.outer(rsd,rsd)*corr**2
Rnoise=np.diag(np.repeat(16*noises,15))
Rcam=Rcam_linear+Rnonlin+Rnoise
Rcross=Rpb@T.T
K=np.linalg.solve(Rcam,(w@Rcross).T).T
qsrc=np.einsum("ij,jk,ik->i",w,Rpp,w)
qrec=np.einsum("ij,jk,ik->i",K,Rcam,K)
rho=np.sqrt(qrec/qsrc)
print("weight-derived mean RGB:",.5+mx/4)
print("camera u mean:",mu,"u standard deviations:",np.sqrt(su))
print("bounded scalar prior beta shapes:",shapes)
print("mean camera RGB:",means,"forward affine slopes:",slopes)
print("response-curve residual SD:",np.sqrt(residuals),"sensor response SD:",np.sqrt(noises))
print("recoverable coefficient correlations:",rho)
print("correlation min/median/max:",rho.min(),np.median(rho),rho.max())
print("coefficient-system condition:",np.linalg.cond(Rcam))
print("source and inverse filter norms:",np.linalg.norm(w),np.linalg.norm(K))
np.savez("/work/inverse_analysis.npz",mean=mx,camera_mean=4*(means-.5),
         slopes=slopes,response_residual_variance=residuals,
         sensor_response_variance=noises,signal_u_variance=su,
         K=K,Rpp=Rpp,Rpb=Rpb,Rbb=Rbb,Rcam=Rcam,rho=rho)
