# WHY: Build weight-derived covariance/scale heuristics for analytic folding. No samples, outputs, or hidden activations are computed.
import numpy as np
from scipy.special import ndtr
W=np.load("/work/source_weights.npz"); S=np.load("/work/weight_scales.npz")
mu=[None]+[S[f"mu{i}"] for i in range(1,6)]
A={i:S[f"A{i}"] for i in range(2,7)}
E=np.zeros((128,192))
sites=[(2,2),(2,5),(5,2),(5,5)]
for q,(y,x) in enumerate(sites):
    for k in range(32):
        a=np.zeros((3,8,8))
        a[:,y-1:y+2,x-2:x+3]=W["conv1_w"][k]
        E[q*32+k]=a.ravel()
R=np.tile(np.eye(32),(1,4))/4
yy,xx=np.indices((8,8)); coords=np.stack([yy.ravel(),xx.ravel()],1)
dist=np.linalg.norm(coords[:,None]-coords[None,:],axis=2)
Q=np.kron(.9*np.ones((3,3))+.1*np.eye(3),np.exp(-dist/2.))
def corr(K):
    s=np.sqrt(np.maximum(np.diag(K),1e-15))
    return np.clip(K/np.outer(s,s),-1,1)
def relucorr(r):
    return (np.sqrt(np.maximum(1-r*r,0))+(np.pi-np.arccos(r))*r-1)/(np.pi-1)
K=E@Q@E.T
sd1=np.tile(mu[1],4)*np.sqrt(np.pi-1)
Cfull=relucorr(corr(K))*np.outer(sd1,sd1)
C1=R@Cfull@R.T
K2=A[2]@C1@A[2].T
C2=relucorr(corr(K2))*np.outer(mu[2],mu[2])*(np.pi-1)
K3=A[3]@C2@A[3].T
C3=(.65*corr(K3)+.35*relucorr(corr(K3)))*np.outer(mu[3],mu[3])
K4=(np.eye(96)+A[4])@C3@(np.eye(96)+A[4]).T
C4=(.8*corr(K4)+.2*relucorr(corr(K4)))*np.outer(mu[4],mu[4])
K5=A[5]@C4@A[5].T
C5=relucorr(corr(K5))*np.outer(mu[5],mu[5])*(np.pi-1)
K6=A[6]@C5@A[6].T
sd6=np.sqrt(np.maximum(np.diag(K6),1e-12))
mu6=sd6/np.sqrt(2*np.pi)
C6=relucorr(corr(K6))*np.outer(sd6,sd6)*(np.pi-1)/(2*np.pi)
attention_shift=.5*C6@W["attn_q"]
mug6=np.maximum(.25*mu6,mu6+attention_shift)
F=W["fc1_w"]; mf=F@mug6+W["fc1_b"]
Cf=.6*F@C6@F.T
sf=np.sqrt(np.maximum(np.diag(Cf),1e-12))
df=ndtr(mf/sf)
for name,a in [("conv6 scale",sd6),("conv6 unpooled center",mu6),
               ("attention correction",attention_shift),("global feature center",mug6),
               ("head folding slopes",df)]:
    print(name,np.round(np.quantile(a,[0,.1,.25,.5,.75,.9,1]),4))
print("attention scale proxy",float(np.sqrt(W["attn_q"]@C6@W["attn_q"])))
print("head pre-offset quantiles",np.round(np.quantile(mf,[0,.25,.5,.75,1]),4))
np.savez("/work/folding_geometry.npz", E=E,R=R,Cfull=Cfull,C1=C1,C2=C2,C3=C3,C4=C4,C5=C5,
         K6=K6,C6=C6,mu6=mu6,mug6=mug6,df=df,mf=mf)
