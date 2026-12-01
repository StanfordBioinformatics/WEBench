# WHY: Compare weight-only covariance projections, including exact padding geometry, while preserving RGB DC gains and prior-weighted kernel energies.
import numpy as np
from scipy.linalg import block_diag
D=np.load("/work/source_weights.npz")
S=np.load("/work/prior_setup.npz")
Q=S["Q"]; xy=S["xy"]; keep=S["keep"]
w=D["conv1_w"]; b=D["conv1_b"]
wc=np.einsum("ac,ocij->oaij",Q,w).reshape(32,45)
N=512
f=np.fft.fftfreq(N)*2*np.pi
Y,X=np.meshgrid(f,f,indexing="ij")
r2=X*X+Y*Y
def cov(alpha,blur):
    ac=np.fft.ifft2((r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*r2)).real
    c=ac[(xy[:,None,0]-xy[None,:,0])%N,(xy[:,None,1]-xy[None,:,1])%N]
    return c/c[0,0]
Cl=(cov(2.5,.5)+cov(3,.4))/2
Cc=(cov(2.8,.5)+cov(3.2,.6))/2
K0=block_diag(3*Cl,.15*Cc,.04*Cc)
# Validity statistics depend only on the specified 64x64 geometry.
centres=np.arange(0,64,2)
valid1=(centres[:,None]+xy[None,:,0]>=0)&(centres[:,None]+xy[None,:,0]<64)
valid2=(centres[:,None]+xy[None,:,1]>=0)&(centres[:,None]+xy[None,:,1]<64)
J=(valid1.astype(float).T@valid1/32)*(valid2.astype(float).T@valid2/32)
m=valid1.mean(0)*valid2.mean(0)
dc_padded=np.einsum("ocp,p->oc",w.reshape(32,3,15),m)
fit=np.linalg.lstsq(np.column_stack([np.ones(32),-dc_padded]),b,rcond=None)[0]
mu_rgb=fit[1:]
mu=Q@mu_rgb
ms=(mu[:,None]*m).reshape(45)
mean_outer=np.repeat(mu,15)
J3=np.tile(J,(3,3))
Kpad=(K0+np.outer(mean_outer,mean_outer))*J3-np.outer(ms,ms)
tidx=np.concatenate([keep+15*c for c in range(3)])
B=np.zeros((3,27))
for c in range(3):
    B[c,c*9:(c+1)*9]=1
dc=wc.reshape(32,3,15).sum(-1)
def make(K):
    A=K[np.ix_(tidx,tidx)]
    AinvBt=np.linalg.solve(A,B.T)
    R=AinvBt@np.linalg.inv(B@AinvBt)
    p=np.linalg.solve(A,K[tidx,:]@wc.T).T
    p+=(dc-p@B.T)@R.T
    d=dc@R.T
    ac=p-d
    vs=np.einsum("oi,ij,oj->o",wc,K,wc)
    vd=np.einsum("oi,ij,oj->o",d,A,d)
    va=np.einsum("oi,ij,oj->o",ac,A,ac)
    gain=np.sqrt((vs-vd)/va)
    return d+gain[:,None]*ac, p, gain
def error(v,K):
    e=-wc.copy()
    e[:,tidx]+=v
    return np.einsum("oi,ij,oj->o",e,K,e)
v0,p0,g0=make(K0)
vp,pp,gp=make(Kpad)
importance=np.sum(D["conv2_w"]**2,axis=(0,2,3))
fold=D["conv1_w"][:,:,:,1:4].copy()
fold[:,:,:,0]+=D["conv1_w"][:,:,:,0]
fold[:,:,:,2]+=D["conv1_w"][:,:,:,4]
vf=np.einsum("ac,ocij->oaij",Q,fold).reshape(32,27)
print("Weight-derived mean diagnostic RGB:",np.round(mu_rgb,5))
print("Interior projection energy gains:",np.round(g0,4))
print("Padding-aware projection energy gains:",np.round(gp,4))
for metric_name,K in [("interior",K0),("padding-aware",Kpad)]:
    den=np.einsum("oi,ij,oj->o",wc,K,wc)
    print("\nMetric",metric_name,"relative weight quadratic error (unweighted / conv2-norm weighted)")
    for name,v in [("fold",vf),("interior raw",p0),("interior energy-preserved",v0),
                   ("padding raw",pp),("padding energy-preserved",vp)]:
        er=error(v,K)
        print(name,round(er.sum()/den.sum(),5),round(er@importance/(den@importance),5))
print("\nRelative difference between energy-preserved designs:",np.linalg.norm(v0-vp)/np.linalg.norm(v0))
print("Padding-aware implied bias adjustment:",np.round(wc@ms-vp@ms[tidx],5))
np.savez("/work/projection_analysis.npz",Q=Q,xy=xy,keep=keep,tidx=tidx,
         K0=K0,Kpad=Kpad,mean_source=ms,mean_rgb=mu_rgb,
         interior=v0,padded=vp,interior_raw=p0,padded_raw=pp,
         gain_interior=g0,gain_padded=gp,dc=dc)
