# WHY: Compute affine weight matrices and covariance-weighted singular spectra, not network outputs.
import numpy as np
Z=np.load('/work/source_arrays.npz'); T=np.load('/work/stats.npz'); G=np.load('/work/geometry.npz')
S,b,A=Z['src_W'],Z['src_b'],Z['src_A']
mu,cov=T['mu'],T['cov']; m,sd=G['mean'],G['sd']
positive=np.where(m/sd>2)[0]
negative=np.where(m/sd<-2)[0]
labels=G['labels']
cancel=[]
for lab in np.unique(labels):
 ids=np.where(labels==lab)[0]
 if len(ids)>1:
  B=A[:,ids]*G['norm'][ids]
  if np.linalg.norm(B.sum(axis=1))<0.01:
   cancel.extend(ids.tolist())
cancel=np.array(cancel)
normal=np.setdiff1d(np.arange(128),np.r_[positive,negative,cancel])
print("positive",positive.tolist(),"negative",negative.tolist(),"cancel",cancel.tolist())
lam,Q=np.linalg.eigh(cov)
L=Q*np.sqrt(np.maximum(lam,0))
for name, B in [
 ('full half linear', .5*A@S),
 ('positive affine, negative zero, cancel zero', .5*A[:,normal]@S[normal]+A[:,positive]@S[positive]),
 ('same retaining cancellation half linear', .5*A[:,np.setdiff1d(np.arange(128),np.r_[positive,negative])]@S[np.setdiff1d(np.arange(128),np.r_[positive,negative])]+A[:,positive]@S[positive])
]:
 s=np.linalg.svd(B@L,compute_uv=False)
 print(name)
 print("weighted singular values",s)
 print("RMS of rank truncations",[(k,float(np.linalg.norm(s[k:])/np.sqrt(12))) for k in range(6,13)])
print("normal groups",len(np.unique(labels[normal])))
print("normal singleton strength std (smallest first)")
for i in sorted(normal,key=lambda i: np.linalg.norm(A[:,i])*sd[i]):
 if np.sum(labels==labels[i])==1:
  print(i,round(np.linalg.norm(A[:,i])*sd[i],5),round(m[i]/sd[i],4))
np.savez('/work/partition.npz',positive=positive,negative=negative,cancel=cancel,normal=normal,L=L)
