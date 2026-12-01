# WHY: Estimate a smooth spatial metric using only first- and second-layer weight-norm balance.
import numpy as np
from scipy.optimize import least_squares
S=np.load("/work/source_weights.npz")
w=S["conv1_w"].reshape(32,3,15)
v=S["conv2_w"]
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=pos[:,None,:]-pos[None,:,:]
N=128
f=(np.arange(N)+.5)*2*np.pi/N-np.pi
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
diffs=np.unique(delta.reshape(-1,2),axis=0)
cosines=np.array([np.cos(dy*fy+dx*fx).reshape(-1) for dy,dx in diffs])
dmap={tuple(d):i for i,d in enumerate(diffs)}
indices=np.array([dmap[tuple(d)] for d in delta.reshape(-1,2)]).reshape(15,15)
L=w.sum(axis=1)
H=w-w.mean(axis=1,keepdims=True)
# Remove the arbitrary folded scale of each second-layer output filter.
vn=v/np.linalg.norm(v.reshape(64,-1),axis=1)[:,None,None,None]
coupling=np.sum(vn*vn,axis=(0,2,3))
coupling/=np.mean(coupling)
def C(alpha,blur):
    p=((r2+(2*np.pi/64)**2)**(-alpha)*np.exp(-blur**2*r2)).reshape(-1)
    p/=p.sum()
    return (cosines@p)[indices]
def forms(par):
    alpha,blur,log_vl,log_vc=par
    Cl=C(alpha,blur)
    Cc=C(alpha+.2,blur+.15)
    energies=np.exp(log_vl)*np.einsum("ip,pq,iq->i",L,Cl,L)
    energies+=np.exp(log_vc)*np.einsum("icp,pq,icq->i",H,Cc,H)
    return energies,Cl,Cc
prior=np.array([1.15,.50,np.log(.9),np.log(.08)])
def residual(par):
    E,_,_=forms(par)
    reg=np.array([(par[0]-prior[0])/.3,(par[1]-prior[1])/.3,
                  (par[2]-prior[2])/.7,(par[3]-prior[3])/.7])
    return np.r_[np.log(E/coupling), .3*reg]
fit=least_squares(residual,prior,
                  bounds=([.7,.15,np.log(.3),np.log(.015)],
                          [1.65,1.2,np.log(2.0),np.log(.3)]),
                  max_nfev=150)
E,Cl,Cc=forms(fit.x)
print("Metric parameters: spectral exponent, blur, luma variance, chroma variance")
print(fit.x[:2],np.exp(fit.x[2:]))
print("R1 luma/chroma",Cl[7,8],Cc[7,8])
print("Weight-norm log residual RMS",np.sqrt(np.mean(np.log(E/coupling)**2)))
print("Columns: filter, calibrated metric norm, normalized downstream column norm")
print(np.column_stack([np.arange(32),np.sqrt(E),np.sqrt(coupling)]).round(3))
print("conv2 row norm min/max",np.linalg.norm(v.reshape(64,-1),axis=1).min(),np.linalg.norm(v.reshape(64,-1),axis=1).max())
np.savez("/work/calibrated_metric.npz",C_luma=Cl,C_chroma=Cc,
         variance_luma=np.exp(fit.x[2]),variance_chroma=np.exp(fit.x[3]),
         parameters=fit.x,downstream_norm=np.sqrt(coupling))
