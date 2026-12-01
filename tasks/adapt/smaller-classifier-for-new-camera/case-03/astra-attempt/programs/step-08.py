# WHY: Build the SensorNet prefix by camera-aware weight projection, sparse nonnegative channel reconstruction, and algebraic bias correction.
import sys
sys.path.insert(0,"/work")
import numpy as np
from weight_design import *
S=np.load("/work/source_weights.npz")
B=np.load("/work/bias_factorization.npz")
C=np.load("/work/camera_affine.npz")
M=np.load("/work/pixel_metric.npz")
N=64
om=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(om,om,indexing="ij"); fy=fy.ravel(); fx=fx.ravel()
freq=np.stack([fy,fx],1); n=len(fy)
Qf=np.zeros((n,3,3))
j=0
for v in M["directions"]:
    for sg in M["sigmas"]:
        sp=np.exp(-sg*sg*(fy*fy+fx*fx)); sp/=sp.sum()
        Qf+=.8*M["coefficients"][j]*sp[:,None,None]*np.outer(v,v)[None,:,:]
        j+=1
ps=(.006+4*np.sin(fy/2)**2+4*np.sin(fx/2)**2)**(-1.5); ps/=ps.sum()
Qf+=.2*ps[:,None,None]*(.9*np.ones((3,3))+.1*np.eye(3))[None,:,:]
EO=np.exp(1j*freq@coords(3,5).T)
EN=np.exp(1j*freq@coords(3,3).T)
by=np.exp(1j*fy[:,None]*np.arange(-5,6))@S["cam_blur"]
bx=np.exp(1j*fx[:,None]*np.arange(-5,6))@S["cam_blur"]
hold=np.cos(fy/2)*np.cos(fx/2)
phase=np.stack([np.ones(n),np.exp(.5j*(fy+fx))*np.cos((fy-fx)/2),
                np.exp(1j*(fy+fx))],axis=1)
H=(by*bx*hold)[:,None]*phase
forward=np.linalg.inv(C["inverse"])
Dsp=np.einsum("ns,nc,cp->npcs",EN,H,forward).reshape(n,3,27)
T=np.einsum("oip,np->nio",S["conv1_w"].reshape(32,3,15),EO)
G=np.einsum("npc,npq,nqd->cd",Dsp.conj(),Qf,Dsp,optimize=True).real
rhs=np.einsum("npc,npq,nqo->co",Dsp.conj(),Qf,T,optimize=True).real
m=np.clip(S["cam_gain"][0]*(S["cam_mix"]@((C["photo_mu"]+2)/4)),.05,.95)
noise=4*S["cam_gamma"]*m**(S["cam_gamma"]-1)*np.sqrt(S["cam_noise"][0]**2+S["cam_noise"][1]**2*m)
G+=np.diag(np.repeat(noise**2,9))
con=np.repeat(forward.T,9,axis=1)
KKT=np.block([[G,con.T],[con,np.zeros((3,3))]])
K=np.linalg.solve(KKT,np.vstack([rhs,S["conv1_w"].sum((2,3)).T]))[:27].T.reshape(32,3,3,3)
F=np.einsum("oc,npc->npo",K.reshape(32,27),Dsp)
def gramfreq(F,extra=None):
    q=Qf if extra is None else Qf*extra[:,None,None]
    return np.einsum("npi,npq,nqj->ij",F.conj(),q,F,optimize=True).real
gt=gramfreq(T); gf=gramfreq(F)
sc=np.clip(np.sqrt(np.diag(gt)/np.maximum(np.diag(gf),1e-12)),.5,2.5)
K*=sc[:,None,None,None]; F*=sc[None,None,:]; gf=gramfreq(F)
pool1=(np.sqrt(np.maximum(np.diag(gramfreq(F,2-2*np.cos(fx))),0))+
       np.sqrt(np.maximum(np.diag(gramfreq(F,2-2*np.cos(fy))),0)))/np.sqrt(2*np.pi)
beta1=S["conv1_b"]+dc(S["conv1_w"],64,2)@C["photo_mu"]
b1=beta1-dc(K,64)@C["camera_mu"]-pool1

# Fixed algebraic head collapse; its coefficients also supply path-norm priorities.
F2=S["fc2_w"]-S["fc2_w"].mean(0)
b2head=S["fc2_b"]-S["fc2_b"].mean()
F1=S["fc1_w"]; nr=np.linalg.norm(F1,axis=1)
r=(F1.sum(1)+S["fc1_b"]/.4)/np.maximum(nr,1e-12)
gate=.5*(1+r/np.sqrt(1+r*r))
head=F2@(gate[:,None]*F1)
head_b=b2head+F2@(gate*S["fc1_b"]+.2*nr/np.sqrt(1+r*r))
imp6=np.sum(head*head,axis=0)
imp5=np.einsum("o,oihw->i",imp6,S["conv6_w"]**2)
imp4=np.einsum("o,oihw->i",imp5,S["conv5_w"]**2)
K4=dense_conv4(S["conv4_w"]); K4[np.arange(96),np.arange(96),1,1]+=1
imp3=np.einsum("o,oihw->i",imp4,K4**2)
imp2=np.einsum("o,oihw->i",imp3,S["conv3_w"]**2)
imp1=np.einsum("o,oihw->i",imp2,S["conv2_w"]**2)
s1,D1,e1=select_dictionary(gf,16,imp1)
mu1=B["mu1"]; mu2=B["mu2"]; mu3=B["mu3"]
Q1=coefficient_cov(gt,mu1)
Q1c=coefficient_cov(gf[np.ix_(s1,s1)],mu1[s1])

# Stage 2: 5x3 -> 3x3, and stride-two -> convolution plus max-pool.
W2=S["conv2_w"]
G2=kernel_gram(W2,Q1,.9)
W2c=np.einsum("oihw,ij->ojhw",W2,D1,optimize=True)
W2c=project_kernel(W2c,.9,shift=.5,ridge=.025)
W2c,G2c,sc2=renormalize(W2c,G2,Q1c,.9)
pool2=pool_shift(W2c,Q1c,.9)
bb2=B["beta2"]-dc(W2c,32)@mu1[s1]-pool2
s2,D2,e2=select_dictionary(G2c,32,imp2)
Q2=coefficient_cov(G2,mu2)
Q2c=coefficient_cov(G2c[np.ix_(s2,s2)],mu2[s2])

# Stage 3: dilation-two 3x3 -> ordinary 3x3; both architectures then pool.
W3=S["conv3_w"]
G3=kernel_gram(W3,Q2,1.05,dilation=2)
W3c=np.einsum("oihw,ij->ojhw",W3,D2,optimize=True)
W3c=project_kernel(W3c,1.05,dilation=2,ridge=.025)
W3c,G3c,sc3=renormalize(W3c,G3,Q2c,1.05)
bb3=B["beta3"]-dc(W3c,16)@mu2[s2]
s3,D3,e3=select_dictionary(G3c,64,imp3)
Q3=coefficient_cov(G3,mu3,std_factor=.95)
Q3c=coefficient_cov(G3c[np.ix_(s3,s3)],mu3[s3],std_factor=.95)

prefix=dict(c1_w=K[s1],c1_b=b1[s1],c2_w=W2c[s2],c2_b=bb2[s2],
            c3_w=W3c[s3],c3_b=bb3[s3])
np.savez("/work/prefix.npz",**prefix)
np.savez("/work/compression_metadata.npz",s1=s1,s2=s2,s3=s3,D1=D1,D2=D2,D3=D3,
         Q1=Q1,Q2=Q2,Q3=Q3,Q3c=Q3c,head=head,head_b=head_b,imp6=imp6,
         beta1=beta1,G3=G3,G3c=G3c)
for stage,sel,err,scale in [(1,s1,e1,sc),(2,s2,e2,sc2),(3,s3,e3,sc3)]:
    print("stage",stage,"selected",sel.tolist(),"weighted tensor residual",round(err,4),
          "norm scaling",np.round(np.quantile(scale,[0,.5,1]),3))
print("first/second pool corrections:",np.quantile(pool1,[0,.5,1]),np.quantile(pool2,[0,.5,1]))
for name,a in prefix.items():
    print(name,a.shape,"range",np.round([a.min(),a.max()],4),"norm",round(np.linalg.norm(a),4))
