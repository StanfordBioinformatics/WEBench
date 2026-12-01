# WHY: Construct the final weight-space repair: robust shared drift removal plus protected contrast rescaling.
import json
import numpy as np
from scipy.optimize import minimize, brentq
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; ab=D["fc1_b"]; B=D["fc2_w"]; bb=D["fc2_b"]
un=np.array([0,3,6,7]); gone=np.array([1,2,4,8,10,11]); targets=np.array([5,9])
L,S,R=np.linalg.svd(A,full_matrices=False)
targetshift=B[targets].mean()-B[un].mean()
reference=(B[un].sum(0)+(B[targets]-targetshift).sum(0))/6
d=reference-B[gone].mean(0); c0=d.mean()
C=np.concatenate([B[ix]-B[ix].mean(0) for ix in [un,np.array([1,2,11]),np.array([4,8,10])]])
signal=np.maximum(S*S-1,0)
initvar=1/(3*128)
gamma=max((np.sum(C*C)/7-128*initvar)/signal.sum(),0)
noise=initvar/3
r=(np.eye(128)-L[:,:8]@L[:,:8].T)@(d-c0)
mad=np.median(np.abs(r-np.median(r)))/.67448975
tau2=max(mad**2-noise,noise*.25)
cov=noise+gamma*signal/3
precision=(L*(1/cov))@L.T
threshold=1.5*np.sqrt(tau2)
def obj(c):
    e=c-d; v=c-c0; av=np.abs(v)
    pen=np.where(av<=threshold,.5*v*v,threshold*(av-.5*threshold)).sum()/tau2
    return .5*e@precision@e+pen, precision@e+np.clip(v,-threshold,threshold)/tau2
res=minimize(obj,np.load("/work/robust_drift_model.npz")["correction"],jac=True,
             method="SLSQP",bounds=[(0,.784)]*128,
             constraints=[{"type":"eq","fun":lambda c:c.sum()-128*c0,
                           "jac":lambda c:np.ones(128)}],
             options={"ftol":1e-10,"maxiter":1000})
assert res.success
c=res.x
Bc=B.copy(); bc=bb.copy()
Bc[gone]+=c; bc[gone]+=bb[un].mean()-bb[gone].mean()
Bc[targets]-=targetshift; bc[targets]-=bb[targets].mean()-bb[un].mean()
G=np.r_[Bc[un],Bc[[1,2,5,11]].mean(0,keepdims=True),
        Bc[[4,8,9,10]].mean(0,keepdims=True)]
_,_,vg=np.linalg.svd(G,full_matrices=False)
Cs=np.r_[Bc[[1,2,11]]-Bc[[1,2,11]].mean(0),
         Bc[[4,8,10]]-Bc[[4,8,10]].mean(0)]
Csperp=Cs-(Cs@vg.T)@vg
_,_,vs=np.linalg.svd(Csperp,full_matrices=False)
Qs=vs[:4].T
Ct=np.array([Bc[5]-Bc[[1,2,11]].mean(0),Bc[9]-Bc[[4,8,10]].mean(0)])
Ctperp=Ct-(Ct@vg.T)@vg-(Ct@Qs)@Qs.T
_,_,vt=np.linalg.svd(Ctperp,full_matrices=False)
Qt=vt[:2].T
K=D["conv6_w"].reshape(128,-1)
def pairs(inds):
    return np.array([Bc[i]-Bc[j] for k,i in enumerate(inds) for j in inds[:k]])
Cu=pairs(un); Cp=np.r_[pairs([1,2,11]),pairs([4,8,10])]
def ratios(C,Ap):
    Z=C@Ap
    return (np.linalg.norm(Z,axis=1)**2/
            (np.linalg.norm(C,axis=1)*np.linalg.norm(Z@K,axis=1)))
rho=float(np.median(ratios(Cu,A)))
As=Qs@(Qs.T@A); At=Qt@(Qt.T@A)
bs=brentq(lambda x:np.mean(ratios(Cp,A+x*As))-rho,0,.7)
bt=brentq(lambda x:np.mean(ratios(Ct,A+bs*As+x*At))-rho,0,.7)
Aaug=np.c_[A,ab]
U1=np.zeros((128,12),dtype=np.float64); V1=np.zeros((12,129),dtype=np.float64)
U1[:,:4]=bs*Qs; V1[:4]=Qs.T@Aaug
U1[:,4:6]=bt*Qt; V1[4:6]=Qt.T@Aaug
U2=np.eye(12,dtype=np.float64)
V2=np.c_[Bc-B,bc-bb].astype(np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/final_design.npz",correction=c,B=Bc,b=bc,Qs=Qs,Qt=Qt,
         beta_sources=bs,beta_targets=bt,rho=rho,tau2=tau2,gamma=gamma)
Ap=A+bs*As+bt*At
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("drift optimizer",res.success,"mean",c.mean(),"std",c.std(),"max",c.max())
print("drift selected",c[[64,76,123]])
print("source beta",bs,"target beta",bt,"reference ratio",rho)
print("ratios source before/after",ratios(Cp,A),ratios(Cp,Ap))
print("ratios target before/after",ratios(Ct,A),ratios(Ct,Ap))
print("protected linear change",np.linalg.norm(G@(U1@V1)))
print("first-layer edit norm",np.linalg.norm(U1@V1),"rank",np.linalg.matrix_rank(U1@V1))
print("second-layer edit norm",np.linalg.norm(V2),"rank",np.linalg.matrix_rank(V2))
print("corrected output norms",np.linalg.norm(Bc,axis=1))
print("effective head weight norms before",np.linalg.norm(B@A,axis=1))
print("effective head weight norms after",np.linalg.norm(Bc@Ap,axis=1))
print("saved /work/answer.npz")
with open("/work/design_summary.json","w") as f:
    json.dump({"method":"robust weight-only shared Adam drift and protected cross-layer contrast balancing",
               "beta_sources":bs,"beta_targets":bt,"reference_ratio":rho,
               "image_tests_run":False},f,indent=2)
