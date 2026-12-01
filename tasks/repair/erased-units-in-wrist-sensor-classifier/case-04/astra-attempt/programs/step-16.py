# WHY: Implement and cross-validate two-sided weight-Gram completion; no network evaluations are used.
import numpy as np, time
from scipy.optimize import minimize, nnls
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
w=np.load("/work/source_weights.npz");geo=np.load("/work/weight_geometry.npz")
B,C,A,a=w["W2"],w["W3"],w["W1"],w["b1"]
lost=w["lost_units"].astype(int);keep=np.setdiff1d(np.arange(16),lost)
active=keep[np.linalg.norm(B[keep],axis=1)>1]
X=geo["X"]
ij=np.triu_indices(320,1)
base=[]
for g in [.1,.3,1,3]:
 K=np.exp(-g*cdist(X,X,"sqeuclidean")/7)
 K=K-K.mean(0)[None,:]-K.mean(1)[:,None]+K.mean()
 base.append(K)
base += [np.outer(a,a), A@A.T, np.ones((320,320))]
base=np.array(base)
sc=np.sqrt(np.mean(base[:,ij[0],ij[1]]**2,axis=1))
base/=sc[:,None,None]
Phi=base[:,ij[0],ij[1]].T
G0=C.T@C;Cp=np.maximum(C,0);Gp=Cp.T@Cp
def targets(tr):
 gb=B[tr]@B[tr].T
 ir=np.triu_indices(len(tr),1)
 # Weight-only calibration of left Gram entries and diagonal.
 ff=np.column_stack([G0[np.ix_(tr,tr)][ir],Gp[np.ix_(tr,tr)][ir],np.ones(len(ir[0]))])
 beta=np.linalg.solve(ff.T@ff+np.diag([1.,1.,1.]),ff.T@gb[ir])
 S=beta[0]*G0+beta[1]*Gp+beta[2]
 xx=np.column_stack([np.diag(G0)[tr],np.ones(len(tr))])
 bb=np.linalg.lstsq(xx,np.diag(gb),rcond=None)[0]
 diag=np.maximum(.2,bb[0]*np.diag(G0)+bb[1])
 np.fill_diagonal(S,diag)
 # PSD completion of the approximate row Gram.
 e,v=eigh(S);S=(v*np.maximum(e,.05))@v.T
 ratio=np.trace(S)/np.trace(gb)
 coeff=nnls(Phi,(B[tr].T@B[tr])[ij])[0]
 T=ratio*np.einsum("i,ijk->jk",coeff,base)
 return S,T,coeff
def complete(tr,eta,scale,maxiter=180,seed=0):
 miss=np.setdiff1d(np.arange(16),tr)
 S,T,coeff=targets(tr);S*=scale
 P=S[np.ix_(miss,tr)]@np.linalg.solve(B[tr]@B[tr].T+.3*np.eye(len(tr)),B[tr])
 rng=np.random.default_rng(seed)
 P=P+rng.normal(0,.015,P.shape)
 full=B.copy()
 def fun(z):
  full[miss]=z.reshape(len(miss),320)
  G=full@full.T
  ft=full@T
  loss=np.sum(G*G)-2*(1-eta)*np.sum(G*S)-2*eta*np.sum(ft*full)
  grad=4*(G@full-(1-eta)*S@full-eta*ft)
  return loss,grad[miss].ravel()
 res=minimize(fun,P.ravel(),jac=True,method="L-BFGS-B",options={"maxiter":maxiter,"ftol":1e-10,"gtol":1e-6})
 full[miss]=res.x.reshape(len(miss),320)
 return full,res.fun,res.nit
metrics=[np.eye(320),geo["H"]@geo["H"],geo["first_angularfull"]]
den=[np.einsum("ij,jk,ik->",B[active],M,B[active]) for M in metrics]
records=[];start=time.time()
for eta in [.003,.03,.3,.8]:
 for scale in [.25,.5,1.]:
  P=[]
  for j in active:
   out,_,nit=complete(keep[keep!=j],eta,scale)
   P.append(out[j])
  P=np.array(P);E=P-B[active]
  score=[np.einsum("ij,jk,ik->",E,M,E)/d for M,d in zip(metrics,den)]
  records.append((*score,eta,scale))
  print("scores, eta, scale",records[-1])
print("seconds",time.time()-start)
np.savez("/work/gram_completion_cv.npz",records=np.array(records))
# Save the self-contained implementation for later weight-only variants.
code = """import numpy as np
from scipy.optimize import minimize,nnls
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
"""
# Persist sufficient deterministic geometry and targets for reuse.
S,T,coef=targets(keep)
np.savez("/work/gram_targets.npz",S=S,T=T,coefficients=coef,base=base)
print("target coefficients",coef,"row norms",np.sqrt(np.diag(S)))
