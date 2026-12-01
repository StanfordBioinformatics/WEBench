# WHY: Construct a fixed family by weight-space quadratic approximations using only weights and calibration moments.
import numpy as np, json
from scipy.special import ndtr
from scipy.ndimage import convolve1d
s=np.load("/work/source_arrays.npz")
t=np.load("/work/statistics.npz")
A,b,M,L=s["W"],s["b"],s["M"],s["L"]
m=t["mean"]; Ce=t["covariance"]*16/15
v=np.diag(Ce).copy()
vs=convolve1d(v.reshape(8,8),np.array([.25,.5,.25]),axis=0,mode="nearest").ravel()
vp=.85*v+.15*vs+0.0004
coords=np.array([(r,c) for r in range(8) for c in range(8)])
dr=coords[:,None,0]-coords[None,:,0]
dc=coords[:,None,1]-coords[None,:,1]
Ks=np.exp(-.5*((dr/1.05)**2+(dc/.8)**2))
Ko=(.5*np.exp(-.5*dr**2)+.5*np.exp(-.5*np.abs(dr)))*np.exp(-dc**2/4.5)*np.cos(1.1*dc)
Cp=np.sqrt(vp[:,None]*vp[None,:])*Ks
Co=np.sqrt(vp[:,None]*vp[None,:])*Ko
Cd=np.diag(vp)
moments={
 "diag": (m,Cd),
 "smooth":(m,Cp),
 "smooth25":(m,.75*Cp+.25*Ce),
 "smooth50":(m,.5*Cp+.5*Ce),
 "smooth75":(m,.25*Cp+.75*Ce),
 "osc":(m,Co),
 "osc50":(m,.5*Co+.5*Ce),
}
# Analytically translated second moments, without evaluating or generating network activations.
ms=np.zeros(64); Ss=np.zeros((64,64))
for rr,cc,wt in [(0,0,.6),(1,0,.1),(-1,0,.1),(0,1,.1),(0,-1,.1)]:
    T=np.zeros((64,64))
    for r in range(8):
        for c in range(8):
            r0,c0=r-rr,c-cc
            if 0<=r0<8 and 0<=c0<8:
                T[8*r+c,8*r0+c0]=1
    ms+=wt*(T@m)
    Ss+=wt*(T@(Ce+np.outer(m,m))@T.T)
Ca=Ss-np.outer(ms,ms)
moments["aug"]=(.8*ms+.2*m,.8*Ca+.2*Cp+.8*.2*np.outer(ms-m,ms-m))
def root(B, inv=False):
    w,q=np.linalg.eigh((B+B.T)/2)
    w=np.maximum(w,max(w.max()*1e-12,1e-14))
    return (q*(1/np.sqrt(w) if inv else np.sqrt(w)))@q.T
nodes,weights=np.polynomial.legendre.leggauss(48)
def metric(mean,cov,mode,ls=1.,ridge=.02):
    Q=M.T@M+ls*(L.T@L)
    if mode=="identity": return np.eye(128)
    if mode=="diag": return np.diag(np.diag(Q))
    # Probability integrals for a Gaussian affine-statistic model, not pointwise execution.
    S=A@cov@A.T
    sd=np.sqrt(np.maximum(np.diag(S),1e-14))
    z=(A@mean+b)/sd
    p=ndtr(z)
    G=np.outer(p,p)
    if mode=="corr":
        rho=np.clip(S/np.outer(sd,sd),-.999999,.999999)
        aa=z[:,None]; bb=z[None,:]
        integral=np.zeros_like(rho)
        for node,wt in zip(nodes,weights):
            u=rho*(node+1)/2
            den=1-u*u
            exponent=-(aa*aa-2*u*aa*bb+bb*bb)/(2*den)
            integral+=wt*np.exp(exponent)/(2*np.pi*np.sqrt(den))
        G+=rho*.5*integral
    np.fill_diagonal(G,p)
    H=Q*G+ridge*np.diag(np.diag(Q))
    return (H+H.T)/2
specs=[
 ("diag","identity",1.,.02),
 ("smooth","diag",1.,.02),
 ("smooth","ind",1.,.02),
 ("smooth","corr",1.,.02),
 ("smooth25","ind",1.,.02),
 ("smooth25","corr",1.,.02),
 ("smooth50","ind",1.,.02),
 ("smooth50","corr",1.,.02),
 ("smooth75","corr",1.,.02),
 ("osc","corr",1.,.02),
 ("osc50","corr",1.,.02),
 ("aug","corr",1.,.02),
 ("smooth50","corr",4.,.02),
 ("smooth50","corr",.1,.02),
 ("smooth50","corr",1.,.10),
 ("smooth25","corr",1.,.10),
]
manifest=[]
for i,(covname,mode,ls,ridge) in enumerate(specs):
    mean,cov=moments[covname]
    C=cov+np.outer(mean,mean)
    H=metric(mean,cov,mode,ls,ridge)
    hs,hi=root(H),root(H,True)
    cs,ci=root(C),root(C,True)
    u,sv,vh=np.linalg.svd(hs@A@cs,full_matrices=False)
    U=(hi@u[:,:32])*np.sqrt(sv[:32])
    V=(np.sqrt(sv[:32])[:,None]*vh[:32])@ci
    path=f"/work/candidate_{i:02d}.npz"
    np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
    err=np.linalg.norm(hs@(U@V-A)@cs)**2
    manifest.append(dict(index=i,path=path,covariance=covname,metric=mode,Lscale=ls,ridge=ridge,weight_objective=err))
    print(i,covname,mode,"L",ls,"ridge",ridge,"weight objective",round(err,6),"max factor",round(max(abs(U).max(),abs(V).max()),4))
with open("/work/candidates.json","w") as f: json.dump(manifest,f,indent=2)
np.save("/work/calibration.npy",s["X_cal"])
