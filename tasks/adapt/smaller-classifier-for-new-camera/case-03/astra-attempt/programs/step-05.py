# WHY: Construct a regularized, camera-aware projection of convolution weight tensors, without evaluating a network.
import numpy as np
from scipy.special import expit
S=np.load("/work/source_weights.npz")
C=np.load("/work/camera_affine.npz")
B=np.load("/work/bias_factorization.npz")
N=48
om=2*np.pi*np.fft.fftfreq(N)
yy,xx=np.meshgrid(om,om,indexing="ij")
fy=yy.ravel(); fx=xx.ravel(); n=len(fy)
ps=(.06+4*np.sin(fy/2)**2+4*np.sin(fx/2)**2)**(-1.15)
ps/=ps.sum()
Q=.85*np.ones((3,3))+.15*np.eye(3)
ev,V=np.linalg.eigh(Q); L=(V*np.sqrt(ev))@V.T
def basis(kh,kw,dil=1):
    oy=(np.arange(kh)-kh//2)*dil
    ox=(np.arange(kw)-kw//2)*dil
    y,x=np.meshgrid(oy,ox,indexing="ij")
    return np.exp(1j*(fy[:,None]*y.ravel()+fx[:,None]*x.ravel()))
blur=S["cam_blur"]
by=np.exp(1j*fy[:,None]*np.arange(-5,6))@blur
bx=np.exp(1j*fx[:,None]*np.arange(-5,6))@blur
hold=np.cos(fy/2)*np.cos(fx/2)
phase=np.stack([np.ones(n),np.exp(.5j*(fy+fx))*np.cos((fy-fx)/2),
                np.exp(1j*(fy+fx))],axis=1)
H=(by*bx*hold)[:,None]*phase
forward=np.linalg.inv(C["inverse"])
E=basis(3,3)
D=np.einsum("ns,nc,cp->npc s",E,H,forward).reshape(n,3,27)
Dq=np.einsum("npc,pq->nqc",D,L)*np.sqrt(ps)[:,None,None]
T=np.einsum("oip,np->nio",S["conv1_w"].reshape(32,3,15),basis(3,5))
Tq=np.einsum("npo,pq->nqo",T,L)*np.sqrt(ps)[:,None,None]
G=np.einsum("npc,npd->cd",Dq.conj(),Dq).real
rhs=np.einsum("npc,npo->co",Dq.conj(),Tq).real
m=np.clip(S["cam_gain"][0]*(S["cam_mix"]@((C["photo_mu"]+2)/4)),.05,.95)
ns=4*S["cam_gamma"]*m**(S["cam_gamma"]-1)*np.sqrt(S["cam_noise"][0]**2+S["cam_noise"][1]**2*m)
G+=np.diag(np.repeat(ns**2,9))
constraint=np.repeat(forward.T,9,axis=1)
target_dc=S["conv1_w"].sum((2,3)).T
KKT=np.block([[G,constraint.T],[constraint,np.zeros((3,3))]])
K=np.linalg.solve(KKT,np.vstack([rhs,target_dc]))[:27].T.reshape(32,3,3,3)
F=np.einsum("oc,npc->npo",K.reshape(32,27),D)
Fq=np.einsum("npo,pq->nqo",F,L)*np.sqrt(ps)[:,None,None]
gt=np.einsum("npi,npj->ij",Tq.conj(),Tq).real
gf=np.einsum("npi,npj->ij",Fq.conj(),Fq).real
scale=np.clip(np.sqrt(np.diag(gt)/np.maximum(np.diag(gf),1e-12)),.7,2.5)
K*=scale[:,None,None,None]
Fq*=scale[None,None,:]
gf=np.einsum("npi,npj->ij",Fq.conj(),Fq).real
# A fixed adjacent-filter-difference correction for the extra first max-pool.
dx=Fq*(np.exp(1j*fx)-1)[:,None,None]
dy=Fq*(np.exp(1j*fy)-1)[:,None,None]
poolcorr=(np.sqrt(np.sum(abs(dx)**2,axis=(0,1)))+
          np.sqrt(np.sum(abs(dy)**2,axis=(0,1))))/np.sqrt(2*np.pi)
w=S["conv1_w"]
fhy=np.array([31/32,1,1.]); fhx=np.array([31/32,31/32,1,1,31/32])
dc=np.einsum("oihw,h,w->oi",w,fhy,fhx)
beta1=S["conv1_b"]+dc@C["photo_mu"]
bias=beta1-K.sum((2,3))@C["camera_mu"]-poolcorr
corr=gf/np.sqrt(np.diag(gf)[:,None]*np.diag(gf)[None,:])
np.fill_diagonal(corr,-1)
print("camera noise std:",ns)
print("filter scale quantiles:",np.quantile(scale,[0,.25,.5,.75,1]))
print("projected coefficient norm quantiles:",np.sqrt(np.quantile(np.diag(gf),[0,.25,.5,.75,1])))
print("nearest projected-filter cosine quantiles:",np.quantile(corr.max(1),[0,.25,.5,.75,1]))
print("pool correction quantiles:",np.quantile(poolcorr,[0,.25,.5,.75,1]))
print("centering residual beta1 quantiles:",np.quantile(beta1,[0,.25,.5,.75,1]))
np.savez("/work/first_projection.npz",w=K,b=bias,gram=gf,source_gram=gt,
         beta=beta1,poolcorr=poolcorr,scale=scale)
