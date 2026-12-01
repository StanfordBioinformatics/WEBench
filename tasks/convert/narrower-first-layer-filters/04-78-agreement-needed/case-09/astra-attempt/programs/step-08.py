# WHY: Optimize a Fourier-domain discrepancy between kernel tensors for filter 30.
# No images, examples, network outputs, or activations enter this calculation.
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz")
pr=np.load("/work/refined_prior.npz")
des=np.load("/work/kernel_designs.npz")
coords=pr["coords"]; I=np.flatnonzero(abs(coords[:,1])<=1); small=coords[I]
ce,cv=np.linalg.eigh(pr["Cc"])
T=np.diag(np.sqrt(ce))@cv.T@pr["Q"]
N=128; f=np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
freq=np.stack([fy.ravel(),fx.ravel()],1)
a,s,lf=pr["parameters"][:3]
r2=(freq*freq).sum(1)
ps=(r2+np.exp(2*lf))**(-a/2)*np.exp(-4*np.pi**2*s*s*r2)
ps/=ps.sum()
E=np.exp(-2j*np.pi*(coords@freq.T))
Et=E[I]
R=(E*ps)@E.conj().T; R=R.real
Rt=R[np.ix_(I,I)]; L=np.linalg.cholesky(Rt)
dc=np.linalg.solve(L,np.ones(9)); H=null_space(dc[None,:])
src=np.einsum("ac,cij->aij",T,z["conv1_w"][30]).reshape(3,15)
Fs=src@E
Ds=src.sum(1)[:,None]*dc[None,:]/(dc@dc)
es=np.einsum("ci,ij,cj->",src,R,src)
radius=np.sqrt(es-np.sum(Ds*Ds))
# x is a direction on the free, DC-preserving spectral-energy sphere.
def to_kernel(x):
    xx=x.reshape(3,8); norm=np.linalg.norm(xx)
    unit=xx/norm
    Y=Ds+radius*unit@H.T
    U=np.linalg.solve(L.T,Y.T).T
    return U,unit,norm
kk=z["conv2_w"][:,30]
eta=float(np.sum(kk.sum((1,2))**2)/(15*np.sum(kk*kk)))
def objective(x, detail=False):
    U,unit,norm=to_kernel(x)
    Ft=U@Et
    diff=Ft-Fs
    mags=np.abs(Ft); ms=np.abs(Fs)
    phase=np.sum(ps*np.sum(np.abs(diff)**2,axis=0))
    amp=np.sum(ps*np.sum((mags-ms)**2,axis=0))
    val=((1-eta)*phase+eta*amp)/es
    if detail: return val,phase/es,amp/es,U
    gm=(1-ms/np.maximum(mags,1e-12))*Ft
    gu=2*np.real(((1-eta)*diff+eta*gm)*ps)@Et.real.T
    gu+=2*np.imag(((1-eta)*diff+eta*gm)*ps)@Et.imag.T
    # dU = dY L^{-1}; dY = radius * dunit H^T.
    gy=np.linalg.solve(L,gu.T).T
    gf=radius*(gy@H)/es
    gx=(gf-unit*np.sum(gf*unit))/norm
    return val,gx.ravel()
starts=[]
for name in ("individual_energy","half_colour_energy","per_colour_gram"):
    u=np.einsum("ac,cij->aij",T,des[name][30]).reshape(3,9)
    x=(u@L-Ds)@H
    starts.append((name,x.ravel()))
results=[]
print("phase-insensitive weight eta:",eta)
for name,x in starts:
    before=objective(x,True)[:3]
    res=minimize(objective,x,jac=True,method="L-BFGS-B",
                 options={"maxiter":250,"ftol":1e-11,"gtol":1e-7,"maxls":30})
    vals=objective(res.x,True)
    print(name,"before",before,"after",vals[:3],"iterations",res.nit,"success",res.success)
    results.append((res.fun,res.x))
best=min(results,key=lambda p:p[0])
u=objective(best[1],True)[3]
uw=np.einsum("ca,aij->cij",np.linalg.inv(T),u.reshape(3,3,3))
ans=des["half_colour_energy"].copy(); ans[30]=uw
np.save("/work/spectral_envelope_design.npy",ans)
print("Alternative filter30 colour-summed kernel:\n",np.round(uw.sum(0),4))
print("Source/target DC error:",np.max(abs(uw.sum((1,2))-z["conv1_w"][30].sum((1,2)))))
for name,us in [("source",src),("alternative",u)]:
    cc=coords if name=="source" else small
    es0=(np.exp(-2j*np.pi*(cc@freq.T)))
    ff=us@es0
    power=np.sum(abs(ff)**2,axis=0)*ps
    cor=[np.sum(power*np.cos(2*np.pi*(freq@np.array(lag))))/power.sum()
         for lag in [(0,0),(0,2),(2,0),(2,2)]]
    print(name,"spectral autocorrelations",np.round(cor,4))
