# WHY: Quantify weight-only norm and kernel constraints for potential matrix completion.
import numpy as np
from scipy.spatial.distance import cdist
w=np.load("/work/source_weights.npz")
A,a,B,C=w["W1"],w["b1"],w["W2"],w["W3"]
keep=np.setdiff1d(np.arange(16),w["lost_units"].astype(int))
active=keep[np.linalg.norm(B[keep],axis=1)>1]
geo=np.load("/work/weight_geometry.npz")
X=geo["X"]
T=B.T@B
ij=np.triu_indices(320,1)
def corr(x,y):return np.corrcoef(np.ravel(x),np.ravel(y))[0,1]
for gamma in [.03,.1,.3,1,3,10]:
 K=np.exp(-gamma*cdist(X,X,"sqeuclidean")/X.shape[1])
 Kc=K-K.mean(0)[None,:]-K.mean(1)[:,None]+K.mean()
 print("kernel",gamma,"raw/centered correlations",corr(K[ij],T[ij]),corr(Kc[ij],T[ij]))
print("norm correlations")
for p in [.5,1,1.5,2,3]:
 aa=np.sum(abs(np.column_stack([A,a]))**p,axis=1)
 for q in [1,2]:
  bb=np.sum(abs(B)**q,axis=0)
  print(p,q,round(corr(aa,bb),4))
# Outgoing squared-norm decomposition in first-layer weight statistics.
desc=np.column_stack([np.ones(320),X,X**2,np.linalg.norm(A,axis=1),np.sum(A*A,axis=1),np.sum(abs(A),axis=1)])
total=np.sum(B[active]**2,axis=0)
fold=np.random.default_rng(5).permutation(320)%5
for lam in [.1,1,10,100]:
 p=np.zeros(320)
 for f in range(5):
  tr=fold!=f;te=~tr
  p[te]=desc[te]@np.linalg.solve(desc[tr].T@desc[tr]+lam*np.eye(desc.shape[1]),desc[tr].T@total[tr])
 print("norm prediction",lam,"corr",corr(p,total),"relMSEcentered",np.sum((p-total)**2)/np.sum((total-total.mean())**2))
# Bias alignment with first-layer outgoing weights.
print("b1 vs B.T b2",corr(a,B.T@w["b2"]))
print("b1 vs B.T C.T b3",corr(a,B.T@C.T@w["b3"]))
