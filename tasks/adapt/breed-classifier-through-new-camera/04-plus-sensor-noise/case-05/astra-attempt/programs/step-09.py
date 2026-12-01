# WHY: Build the final network by analytic camera inversion and weight-norm restoration, using only weights and camera equations.
import numpy as np
from scipy.linalg import solve
from scipy.special import roots_jacobi
import json

z=np.load("/work/source_arrays.npz")
mu=np.load("/work/camera_linearization.npz")["mu"]
N=256
w=2*np.pi*np.fft.fftfreq(N)
L=4*np.sin(w[:,None]/2)**2+4*np.sin(w[None,:]/2)**2
beta,antialias,corner=2.7,.375,.05
S=(corner**2+L)**(-beta/2)*np.exp(-antialias*L)
S/=S.mean()
blur=z["cam_blur"]

def axis_grams(taps):
    centers=2*np.arange(32)
    pos=centers[:,None]+np.asarray(taps)[None,:]
    valid=(pos>=0)&(pos<64)
    ext=(pos[:,:,None]+np.arange(-5,6)[None,None,:])%126
    ext=np.where(ext>63,126-ext,ext)
    F=np.sum(np.exp(1j*w[:,None,None,None]*(ext-centers[:,None,None])[None,...])
             *blur[None,None,None,:],axis=-1)*valid[None,...]
    U=np.exp(1j*w[:,None,None]*np.asarray(taps)[None,None,:])*valid[None,...]
    def gram(a,b):
        return np.einsum("nqt,nqs->nts",a,b.conj(),optimize=True)/32
    return {k:gram(a,b) for k,a,b in [("bb",F,F),("sb",U,F),("ss",U,U)]},valid

gh,mh=axis_grams(np.arange(-1,2))
gw,mw=axis_grams(np.arange(-2,3))
R={}
for kind in ["bb","sb","ss"]:
    R[kind]=(np.einsum("ij,iab,jcd->acbd",S,gh[kind],gw[kind],optimize=True).real/(N*N)).reshape(15,15)

masks=(mh[:,None,:,None]*mw[None,:,None,:]).reshape(1024,15).astype(float)
valid=masks.mean(axis=0)
Vm=masks.T@masks/1024-np.outer(valid,valid)
K=z["conv1_w"].reshape(32,3,15)
Kflat=K.reshape(32,45)

# Estimate a PSD colour metric by balancing norms of the stored, BN-folded kernels.
pairs=[(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
V=np.stack([(1 if a==b else 2)*np.einsum("oi,ij,oj->o",K[:,a],R["ss"],K[:,b])
            for a,b in pairs],axis=1)
Pmean=np.kron(np.outer(mu,mu),Vm)
mean_energy=np.einsum("oi,ij,oj->o",Kflat,Pmean,Kflat)
coef=np.linalg.lstsq(V,1-mean_energy,rcond=None)[0]
C=np.zeros((3,3))
for value,(a,b) in zip(coef,pairs):
    C[a,b]=C[b,a]=value
assert np.linalg.eigvalsh(C).min()>0

A=z["cam_gain"][0]*z["cam_mix"]
H=np.cos(w[:,None]*np.arange(-5,6)[None,:])@blur
B=H[:,None]*H[None,:]
blur_variance=float(np.mean(S*B**2))
Q=A@C@A.T
qmean=A@mu
qvar=np.diag(Q)*blur_variance
rowsum=A.sum(axis=1)
slope=[]; intercept=[]; sensor=[]; nonlinear=[]
for c in range(3):
    lo,hi=-2*rowsum[c],2*rowsum[c]
    m=(qmean[c]-lo)/(hi-lo)
    var=qvar[c]/(hi-lo)**2
    concentration=m*(1-m)/var-1
    alpha,betad=m*concentration,(1-m)*concentration
    assert alpha>0 and betad>0
    nodes,wt=roots_jacobi(192,betad-1,alpha-1)
    wt/=wt.sum()
    q=lo+(hi-lo)*(nodes+1)/2
    gamma=z["cam_gamma"][c]
    f=2*((1+q/2)**gamma-1)
    fp=gamma*(1+q/2)**(gamma-1)
    fpp=gamma*(gamma-1)/2*(1+q/2)**(gamma-2)
    nq=16*(z["cam_noise"][0]**2+z["cam_noise"][1]**2*(.5+.25*q))
    fmean=f+.5*fpp*nq
    a=(wt@((q-qmean[c])*fmean))/qvar[c]
    cc=wt@fmean-a*qmean[c]
    slope.append(a); intercept.append(cc)
    sensor.append(wt@(fp*fp*nq))
    nonlinear.append(wt@((fmean-a*q-cc)**2))
slope=np.array(slope); intercept=np.array(intercept)
sensor=np.array(sensor); nonlinear=np.array(nonlinear)
T=np.diag(slope)@A
ym=T@mu+intercept

P=np.kron(C,R["ss"])+Pmean
X=np.kron(C@T.T,R["sb"])+np.kron(np.outer(mu,ym),Vm)
G=np.kron(T@C@T.T,R["bb"])+np.kron(np.outer(ym,ym),Vm)
G+=np.kron(np.diag(sensor),np.diag(valid))
curvature=-np.sqrt(nonlinear/(2*qvar*qvar))
Cnl=2*np.outer(curvature,curvature)*(Q*Q)
Rnl=R["bb"]**2/np.sqrt(np.outer(valid,valid))
G+=np.kron(Cnl,Rnl)
G=(G+G.T)/2

J=solve(G,(Kflat@X).T,assume_a="pos").T
target_norm2=np.einsum("oi,ij,oj->o",Kflat,P,Kflat)
inverse_norm2=np.einsum("oi,ij,oj->o",J,G,J)
gain=np.sqrt(target_norm2/inverse_norm2)
J*=gain[:,None]

names=["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
       "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
       "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
answer={k:np.array(z[k],dtype=np.float64,copy=True) for k in names}
answer["conv1_w"]=J.reshape(32,3,3,5)
kd=(K*valid).sum(axis=-1)
jd=(J.reshape(32,3,15)*valid).sum(axis=-1)
answer["conv1_b"]=z["conv1_b"]+kd@mu-jd@ym
for k,a in answer.items():
    assert a.shape==z[k].shape and a.dtype==np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**answer)

alignment=np.einsum("oi,ij,oj->o",Kflat,X,J)
norm2=np.einsum("oi,ij,oj->o",J,G,J)
relative_error=np.sqrt(np.maximum(0,target_norm2+norm2-2*alignment)/target_norm2)
print("Final colour metric:\n",C)
print("metric eigenvalues:",np.linalg.eigvalsh(C))
print("weight-norm balancing residual RMS:",np.sqrt(np.mean((V@coef+mean_energy-1)**2)))
print("response slopes:",slope,"intercepts:",intercept)
print("kernel norm-restoration gains:",np.round(gain,4))
print("weight-space relative error quantiles:",
      np.quantile(relative_error,[0,.25,.5,.75,1]))
print("max submitted magnitude:",max(np.max(np.abs(a)) for a in answer.values()))
print("unchanged arrays:",[k for k in names if np.array_equal(answer[k],z[k])])
print("Saved /work/answer.npz with",len(answer),"float64 arrays.")
with open("/work/design_summary.json","w") as f:
    json.dump({"method":"finite-support regularized camera inverse with kernel norm restoration",
               "modified":["conv1_w","conv1_b"],"beta":beta,"antialias":antialias,
               "reference":mu.tolist(),"colour_metric":C.tolist(),
               "response_slope":slope.tolist(),"response_intercept":intercept.tolist(),
               "normalization_gain":gain.tolist(),"network_executions":0},f,indent=2)
