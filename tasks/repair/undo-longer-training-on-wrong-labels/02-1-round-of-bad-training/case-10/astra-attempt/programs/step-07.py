# WHY: Test a low-rank analytic inverse of label-flow deformation against unchanged trunk weight covariance.
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize_scalar
np.set_printoptions(precision=5,suppress=True,linewidth=180)
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; B=W["fc2_w"]; L=np.eye(12)-W["mislabel_matrix"].T
Ac=A-A.mean(1)[:,None]
part=np.clip((np.sum(Ac**2,axis=1)-.32)/.15,0,1)
shift=np.zeros(12)
shift[[0,4,7]]=.024
shift[[5,6,11]]=.035
shift[1]=-.019;shift[9]=-.013
Bc=B+shift[:,None]*part
Q=np.c_[B[1]-B[[0,4,7]].mean(0),B[9]-B[[5,6,11]].mean(0)]
qm=np.stack([np.mean((B[t]-B[r])*expit((Bc[r]+.04)/.05),axis=0)
             for r,t in [(np.array([0,4,7]),1),(np.array([5,6,11]),9)]],axis=1)
qm=.08*np.tanh(qm/.08)
d=part*(.5*(Q@np.array([.080,.110]))+.5*(qm@np.array([.175,.220])))
A0=A-d[:,None]
Bz=Bc-Bc.mean(0)
G=Bz.T@L@Bz
H=G@Ac
print("Mean repair vector mean/std/range",d.mean(),d.std(),d.min(),d.max())
print("G singulars",np.linalg.svd(G,compute_uv=False)[:8])
print("H norm",np.linalg.norm(H),"A0 norm",np.linalg.norm(A0))
print("Per-class centered weight norm; first-layer pullback norm; pullback ratio:")
for j in range(12):
    p=A0.T@Bz[j]
    print(j,np.linalg.norm(Bz[j]),np.linalg.norm(p),np.linalg.norm(p)/np.linalg.norm(Bz[j]))
C=W["conv6_w"].reshape(128,-1)
Cs=W["conv6_w"].sum((2,3))
Ks={"full":C@C.T,"spatial_sum":Cs@Cs.T}
for center in [False,True]:
    P=np.eye(128)-np.ones((128,128))/128 if center else np.eye(128)
    for name,K in Ks.items():
        K=P@K@P
        ev,vec=np.linalg.eigh(K)
        for r in [8,12,20,128]:
            V=vec[:,-r:]
            k=V.T@K@V
            base=(A0@P)@V
            direction=(H@P)@V
            def loss(t,ret=False):
                gram=(base+t*direction).T@(base+t*direction)
                # A scalar covariance scale and isotropic initialization variance are nuisance terms.
                design=np.stack([k.ravel(),np.eye(r).ravel()],axis=1)
                fit=np.linalg.lstsq(design,gram.ravel(),rcond=None)[0]
                err=np.mean((gram.ravel()-design@fit)**2)
                return (err,fit) if ret else err
            opt=minimize_scalar(loss,bounds=(-.3,.5),method="bounded")
            print("center",center,name,"rank",r,"alpha",opt.x,
                  "relative residual",opt.fun/loss(0),"scale/noise",loss(opt.x,True)[1])
np.savez("/work/analytic_components.npz",part=part,shift=shift,Bc=Bc,d=d,H=H,G=G,A0=A0)
