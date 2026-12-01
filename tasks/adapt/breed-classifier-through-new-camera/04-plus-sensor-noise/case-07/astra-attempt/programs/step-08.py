# WHY: Refine the weight-only metric for the exact first-layer zero-padding geometry, without evaluating any input.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_arrays.npz")
M=np.load("/work/spectral_metric.npz")
K=D["conv1_w"]; b=D["conv1_b"]; basis=M["basis"]
hm=[np.array([0.,1,1]),np.ones(3)]
wm=[np.array([0.,0,1,1,1]),np.ones(5),np.array([1.,1,1,1,0])]
hp=[1/32,31/32]; wp=[1/32,30/32,1/32]
masks=[]; probs=[]
for i in range(2):
    for j in range(3):
        masks.append(hm[i][:,None]*wm[j][None,:]); probs.append(hp[i]*wp[j])
masks=np.array(masks); probs=np.array(probs)
valid=np.einsum("s,shw->hw",probs,masks)
dc=np.einsum("ochw,hw->oc",K,valid)
fitmean=np.linalg.lstsq(np.column_stack([-dc,np.ones(32)]),b,rcond=None)[0]
mu=fitmean[:3]
print("Boundary-aware mean RGB:",.5+.25*mu,
      "common shift",fitmean[3],
      "residual RMS",np.sqrt(np.mean((b+dc@mu-fitmean[3])**2)))
mean_by_border=np.einsum("ochw,shw,c->os",K,masks,mu)
vmean=(mean_by_border**2)@probs-(mean_by_border@probs)**2
N=128
power=np.zeros((32,3,N,N))
for mask,p in zip(masks,probs):
    z=np.einsum("ac,ochw->oahw",basis,K*mask)
    power+=p*np.abs(np.fft.fft2(z,s=(N,N)))**2
f=2*np.pi*np.fft.fftfreq(N)
yy,xx=np.meshgrid(f,f,indexing="ij")
rho=.08**2+4*np.sin(yy/2)**2+4*np.sin(xx/2)**2
def energies(par):
    alpha,delta,lr1,lr2,ll=par
    S=rho**(-alpha/2); S/=S.mean()
    C=rho**(-(alpha+delta)/2); C/=C.mean()
    e=(power[:,0]*S).mean(axis=(1,2))
    e+=np.exp(lr1)*(power[:,1]*C).mean(axis=(1,2))
    e+=np.exp(lr2)*(power[:,2]*C).mean(axis=(1,2))
    return np.exp(ll)*e+vmean
def residual(par):
    return np.r_[np.log(energies(par)),.15*(par[0]-2.6),.15*(par[1]-.4),
           .1*(par[2]-np.log(.035)),.1*(par[3]-np.log(.06))]
start=np.r_[M["params"],np.log(3.64)]
fit=least_squares(residual,start,
    bounds=([1.8,0,np.log(.005),np.log(.005),np.log(.5)],
            [4,1.5,np.log(.3),np.log(.3),np.log(8.)]),
    loss="soft_l1",f_scale=.3)
print("Boundary-aware metric parameters:",fit.x)
print("Luma/chroma eigenvalues:",np.exp(fit.x[4])*np.r_[1,np.exp(fit.x[2:4])])
print("Log energy std:",np.std(np.log(energies(fit.x))))
print("Kernel energies:",np.round(energies(fit.x),3))
print("Border mean variance contributions:",np.round(vmean,4))
np.savez("/work/boundary_metric.npz",params=fit.x,mean=mu,basis=basis,
         masks=masks,probs=probs,valid=valid,energies=energies(fit.x))
