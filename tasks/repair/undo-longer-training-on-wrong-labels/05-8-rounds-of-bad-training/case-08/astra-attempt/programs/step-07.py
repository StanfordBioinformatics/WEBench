# WHY: Refine the weight-only Adam-drift estimate with a robust prior, and calculate cross-layer balance under analytic low-rank edits.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz"); M=np.load("/work/drift_model.npz")
A=D["fc1_w"]; ab=D["fc1_b"]; B=D["fc2_w"]; bb=D["fc2_b"]
un=np.array([0,3,6,7]); gone=np.array([1,2,4,8,10,11]); targets=np.array([5,9])
L,S,R=np.linalg.svd(A,full_matrices=False)
d=B[un].mean(0)-B[gone].mean(0)
c0=float(M["c0"]); tau2=float(M["tau2"]); gamma=float(M["gamma"]); noise=float(M["noise"])
cov=noise+(1/4+1/6)*gamma*np.maximum(S*S-1,0)
precision=(L*(1/cov))@L.T
threshold=1.5*np.sqrt(tau2)
def obj(c):
    e=c-d; v=c-c0; a=np.abs(v)
    penalty=np.where(a<=threshold,.5*v*v,threshold*(a-.5*threshold)).sum()/tau2
    grad=precision@e+np.clip(v,-threshold,threshold)/tau2
    return .5*e@precision@e+penalty,grad
res=minimize(obj,M["correction"],jac=True,method="SLSQP",
             bounds=[(0,.784)]*128,
             constraints=[{"type":"eq","fun":lambda c:c.sum()-128*c0,
                           "jac":lambda c:np.ones(128)}],
             options={"ftol":1e-10,"maxiter":1000})
c=res.x
Bc=B.copy(); bc=bb.copy()
Bc[gone]+=c; bc[gone]+=bb[un].mean()-bb[gone].mean()
Bc[targets]-=B[targets].mean()-B[un].mean()
bc[targets]-=bb[targets].mean()-bb[un].mean()
T=np.r_[Bc[[1,2,5,11]]-Bc[[1,2,5,11]].mean(0),
        Bc[[4,8,9,10]]-Bc[[4,8,9,10]].mean(0)]
G=np.r_[Bc[un],Bc[[1,2,5,11]].mean(0,keepdims=True),Bc[[4,8,9,10]].mean(0,keepdims=True)]
_,_,vg=np.linalg.svd(G,full_matrices=False)
Tperp=T-(T@vg.T)@vg
_,_,vt=np.linalg.svd(Tperp,full_matrices=False); Q=vt[:6].T
K=D["conv6_w"].reshape(128,-1)
pairs={}
for name,inds in [("unaffected",un),("removed_dogs",[1,2,11]),("removed_cats",[4,8,10])]:
    pairs[name]=np.array([Bc[i]-Bc[j] for k,i in enumerate(inds) for j in inds[:k]])
pairs["targets"]=np.array([Bc[5]-Bc[[1,2,11]].mean(0),Bc[9]-Bc[[4,8,10]].mean(0)])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("optimizer",res.success,res.message)
print("c quantiles",np.quantile(c,[0,.05,.25,.5,.75,.95,1]),"norm",np.linalg.norm(c))
print("c selected",c[[64,76,123]])
print("row norms",np.linalg.norm(Bc,axis=1))
for beta in [0,.15,.25,.35,.5,.75]:
    Ap=A+beta*Q@(Q.T@A)
    print("beta",beta,"edit norm",np.linalg.norm(Ap-A))
    for name,C in pairs.items():
        z=C@Ap
        ag=np.linalg.norm(z,axis=1)/np.linalg.norm(C,axis=1)
        kg=np.linalg.norm(z@K,axis=1)/np.linalg.norm(z,axis=1)
        print(name,"ratios",ag/kg,"mean",np.mean(ag/kg))
print("C Q strength fractions")
for name,C in pairs.items():
    print(name,np.linalg.norm(C@Q,axis=1)/np.linalg.norm(C,axis=1))
np.savez("/work/robust_drift_model.npz",correction=c,B=Bc,b=bc,Q=Q,
         c0=c0,tau2=tau2,gamma=gamma,noise=noise)
