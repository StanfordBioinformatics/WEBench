# WHY: Derive camera-inverting first-layer filters from covariance operators and source weights only.
import numpy as np
from scipy.linalg import solve
D=np.load('/work/source_arrays.npz')
P=np.load('/work/prior_fit.npz')
mu=np.load('/work/weight_analysis.npz')['bias_mu']
w=D['conv1_w'].reshape(32,45)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=coords[:,None,:]-coords[None,:,:]
blur=D['cam_blur']; shifts=np.arange(-5,6)
bauto=np.convolve(blur,blur); ashifts=np.arange(-10,11)
Pl=np.ones((3,3))/3; Pc=np.eye(3)-Pl
def kernel(d,ell):
    return (d==0).astype(float) if ell==0 else np.exp(-d*d/(2*ell**2))
def covmat(kind,dd):
    out=np.zeros((3,3)+dd.shape[:-1])
    for n,ell in enumerate(P['ells']):
        color=P['theta'][2*n]*Pl+P['theta'][2*n+1]*Pc
        if not np.any(color): continue
        factors=[]
        for axis in range(2):
            d=dd[...,axis]
            if kind==0: k=kernel(d,ell)
            else:
                taps,ss=(blur,shifts) if kind==1 else (bauto,ashifts)
                k=np.sum(kernel(d[...,None]+ss,ell)*taps,axis=-1)
            factors.append(k)
        out+=color[(slice(None),slice(None))+(None,)*(dd.ndim-1)]*(factors[0]*factors[1])
    return out
def patch(C):
    return C.transpose(0,2,1,3).reshape(45,45)
Cxx=patch(covmat(0,delta))
Cxb=patch(covmat(1,delta))
Cbb=patch(covmat(2,delta))
A=D['cam_gain'][0]*D['cam_mix']
mt=A@mu
u=.5+.25*mt
gam=D['cam_gamma']
slope=gam*(2*u)**(gam-1)
mz=2*((2*u)**gam-1)
B=np.diag(slope)@A
BT=np.kron(B,np.eye(15))
noise_t=16*(D['cam_noise'][0]**2+D['cam_noise'][1]**2*u)
noise_z=slope**2*noise_t
Cyy=BT@Cbb@BT.T+np.diag(np.repeat(noise_z,15))
Cxy=Cxb@BT.T
K=solve(Cyy,Cxy.T,assume_a='pos').T
new=w@K
target_energy=np.einsum('ij,jk,ik->i',w,Cxx,w)
explained_energy=np.einsum('ij,jk,ik->i',new,Cyy,new)
corr=np.sqrt(explained_energy/target_energy)
print("Mean pre-response pixel",u,"tangent slopes",slope)
print("Pre-response standard deviations", np.sqrt(np.diag(A@covmat(2,np.array([0,0]))@A.T))/4)
print("Analytic filter correlations:",np.round(corr,3))
print("Correlation range and mean:",corr.min(),corr.max(),corr.mean())
gain=1/corr
print("Variance-restoring gains:",np.round(gain,3))
print("First-layer coefficient range:",new.min(),new.max())
np.savez('/work/operator_analysis.npz',Cxx=Cxx,Cxb=Cxb,Cbb=Cbb,mu=mu,coords=coords,
         tangent_slope=slope,tangent_mu=mz,Cyy=Cyy,Cxy=Cxy,
         wiener_filters=new,correlation=corr,target_energy=target_energy)
