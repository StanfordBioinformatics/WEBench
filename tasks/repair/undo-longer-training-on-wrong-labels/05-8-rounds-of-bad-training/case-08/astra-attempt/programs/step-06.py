# WHY: Estimate monotone Adam drift with a weight-space prior, and diagnose a protected low-rank contrast edit.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; ab=D["fc1_b"]; B=D["fc2_w"]; bb=D["fc2_b"]
L,S,R=np.linalg.svd(A,full_matrices=False)
un=np.array([0,3,6,7]); gone=np.array([1,2,4,8,10,11]); targets=np.array([5,9])
d=B[un].mean(0)-B[gone].mean(0)
c0=d.mean()
P=L[:,:8]@L[:,:8].T
r=(np.eye(128)-P)@(d-c0)
noise=1/(3*128)*(1/4+1/6)
mad=np.median(np.abs(r-np.median(r)))/.67448975
tau2=max(mad**2-noise,noise*.25)
C=np.concatenate([B[ix]-B[ix].mean(0) for ix in [un,np.array([1,2,11]),np.array([4,8,10])]])
total=np.sum(C*C)/7
signal=np.maximum(S*S-1.,0)
gamma=max((total-128/(3*128))/signal.sum(),0)
cov=noise+(1/4+1/6)*gamma*signal
precision=(L*(1/cov))@L.T
# The optimization compares weights only. Constraints express monotone absent-label updates.
def obj(c):
    e=c-d
    v=c-c0
    return .5*e@precision@e+.5*(v@v)/tau2, precision@e+v/tau2
res=minimize(obj,np.full(128,c0),jac=True,method="SLSQP",
             bounds=[(0,.784)]*128,
             constraints=[{"type":"eq","fun":lambda c:c.sum()-128*c0,
                           "jac":lambda c:np.ones(128)}],
             options={"ftol":1e-10,"maxiter":1000})
c=res.x
Bc=B.copy(); bc=bb.copy()
Bc[gone]+=c
bc[gone]+=bb[un].mean()-bb[gone].mean()
targetshift=B[targets].mean()-B[un].mean()
Bc[targets]-=targetshift
bc[targets]-=bb[targets].mean()-bb[un].mean()
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("optimizer",res.success,res.message)
print("prior: c0, noise, MAD, tau, gamma",c0,noise,mad,np.sqrt(tau2),gamma)
print("correction quantiles",np.quantile(c,[0,.05,.25,.5,.75,.95,1]))
print("correction std/norm",c.std(),np.linalg.norm(c))
print("corrected row means",Bc.mean(1))
print("corrected row norms",np.linalg.norm(Bc,axis=1))
print("target shift",targetshift)
K=D["conv6_w"].reshape(128,-1)
T=[]
for inds,t in [([1,2,11],5),([4,8,10],9)]:
    v=Bc[t]-Bc[inds].mean(0); q=v@A
    print("target contrast",t,"norm",np.linalg.norm(v),"A gain",np.linalg.norm(q)/np.linalg.norm(v),
          "trunk gain",np.linalg.norm(q@K)/np.linalg.norm(q),"mean",v.mean())
    group=inds+[t]
    T.extend(Bc[group]-Bc[group].mean(0))
T=np.array(T)
G=np.r_[Bc[un],Bc[[1,2,5,11]].mean(0,keepdims=True),Bc[[4,8,9,10]].mean(0,keepdims=True)]
ug,sg,vg=np.linalg.svd(G,full_matrices=False)
Tperp=T-(T@vg.T)@vg
ut,st,vt=np.linalg.svd(Tperp,full_matrices=False)
Q=vt[:6].T
print("within-group projected singular",st)
print("protected residual",np.linalg.norm(G@Q))
print("projected A singular",np.linalg.svd(Q.T@A,compute_uv=False))
print("full A norm",np.linalg.norm(A),"projected A norm",np.linalg.norm(Q.T@A))
print("c values\n",c)
np.savez("/work/drift_model.npz",correction=c,B=Bc,b=bc,Q=Q,
         c0=c0,tau2=tau2,gamma=gamma,noise=noise)
