# WHY: Build camera moment operators and a regularized coefficient-space inverse from weights and analytic camera equations only.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm
D=np.load("/work/source_arrays.npz")
M=np.load("/work/spectral_metric.npz")
Q=np.load("/work/weight_diagnostics.npz")
K=D["conv1_w"]; k=K.reshape(32,-1)
A=D["cam_gain"][0]*D["cam_mix"]; gam=D["cam_gamma"]
mu=Q["mean_common"]
alpha,extra,lr1,lr2=M["params"]; basis=M["basis"]
lam=1/np.exp(np.mean(np.log(M["norm_metric_energy"])))
eig=lam*np.array([1,np.exp(lr1),np.exp(lr2)])
N=128
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
rho=float(M["cutoff"])**2+4*np.sin(fy/2)**2+4*np.sin(fx/2)**2
Sl=rho**(-alpha/2); Sl/=Sl.mean()
Sc=rho**(-(alpha+extra)/2); Sc/=Sc.mean()
S=np.stack([Sl,Sc,Sc])*eig[:,None,None]
Srgb=np.einsum("ac,axy,ad->cdxy",basis,S,basis)
t=np.arange(-5,6)
hb=np.cos(f[:,None]*t)@D["cam_blur"]
B=hb[:,None]*hb[None,:]
Cblur=np.mean(Srgb*B[None,None]**2,axis=(-2,-1))
umean=.5+.25*A@mu
uvar=np.diag(A@Cblur@A.T)/16
r=A.sum(axis=1); lo=.5-.5*r
means=[]; slopes=[]; noise=[]; residual=[]
hn,hw=roots_hermitenorm(32); hw/=hw.sum()
for c in range(3):
    m=(umean[c]-lo[c])/r[c]; var=uvar[c]/r[c]**2
    concentration=m*(1-m)/var-1
    aa=m*concentration; bb=(1-m)*concentration
    z,w=roots_jacobi(192,bb-1,aa-1); w/=w.sum()
    u=lo[c]+r[c]*(z+1)/2
    sig=np.sqrt(D["cam_noise"][0]**2+D["cam_noise"][1]**2*u)
    v=np.clip(u[:,None]+sig[:,None]*hn[None,:],0,1)
    y=2*((2*v)**gam[c]-1)
    ym=y@hw
    ynvar=np.maximum(0,(y*y)@hw-ym*ym)
    ey=w@ym
    xu=4*(u-umean[c])
    cross=w@(xu*(ym-ey))
    slope=cross/(16*uvar[c])
    vr=w@((ym-ey)**2)-slope*slope*16*uvar[c]
    means.append(ey); slopes.append(slope)
    noise.append(w@ynvar); residual.append(max(vr,0))
    print("channel",c,"beta params",aa,bb,"u mean/std",umean[c],np.sqrt(uvar[c]),
          "y mean",ey,"effective slope",slope,
          "noise/residual std",np.sqrt(noise[-1]),np.sqrt(residual[-1]))
means=np.array(means); slopes=np.array(slopes)
noise=np.array(noise); residual=np.array(residual)
J=np.diag(slopes)@A
# The leading nonlinear response residual is quadratic in shared brightness.
# Its stationary covariance is modeled by squared blurred-luminance correlation.
Rl=np.fft.ifft2(Sl*B*B).real
Rg=(Rl/Rl[0,0])**2
q=np.sqrt(residual)
Csrc=np.fft.ifft2(Srgb,axes=(-2,-1)).real
Ccross=np.fft.ifft2(np.einsum("cdxy,ed->cexy",Srgb*B[None,None],J),axes=(-2,-1)).real
Cmeas=np.fft.ifft2(np.einsum("ac,cdxy,bd->abxy",J,Srgb*B[None,None]**2,J),axes=(-2,-1)).real
Cmeas+=np.einsum("a,b,xy->abxy",q,q,Rg)
for c in range(3):
    Cmeas[c,c,0,0]+=noise[c]
positions=np.array([(c,h,w) for c in range(3) for h in range(-1,2) for w in range(-2,3)])
def matrix(C):
    c,h,w=positions.T
    return C[c[:,None],c[None,:],(h[:,None]-h[None,:])%N,(w[:,None]-w[None,:])%N]
Cpp=matrix(Csrc); Cpy=matrix(Ccross); Cyy=matrix(Cmeas)
T=np.linalg.solve(Cyy,Cpy.T).T
new=k@T
e0=np.einsum("oi,ij,oj->o",k,Cpp,k)
e1=np.einsum("oi,ij,oj->o",new,Cyy,new)
align=np.sqrt(np.maximum(e1/e0,0))
print("Source metric eigenvalues:",eig)
print("Source pixel standard deviations:",np.sqrt(np.diag(Csrc[:,:,0,0]))/4)
print("Kernel operator alignments:",np.round(align,3))
print("Equal-energy multipliers:",np.round(1/align,3))
print("Source DC vs inverse composite DC (first 12 kernels):")
print(np.round(np.concatenate([K.sum(axis=(2,3)),new.reshape(K.shape).sum(axis=(2,3))@J],axis=1)[:12],3))
print("New kernel norm/source norm:",np.round(np.linalg.norm(new,axis=1)/np.linalg.norm(k,axis=1),2))
np.savez("/work/inverse_design.npz",kernel=new.reshape(K.shape),Cpp=Cpp,Cpy=Cpy,Cyy=Cyy,
         eig=eig,J=J,source_mean=mu,camera_mean=means,noise=noise,residual=residual,
         alignment=align,Sl=Sl,Sc=Sc,B=B,basis=basis)
