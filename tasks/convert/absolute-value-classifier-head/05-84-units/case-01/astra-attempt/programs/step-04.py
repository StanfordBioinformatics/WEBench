# WHY: Measure merge opportunities using only augmented weight tensors and the supplied mean/covariance.
import numpy as np
from scipy.linalg import block_diag
z=np.load('/work/source_arrays.npz'); st=np.load('/work/structure.npz'); m=np.load('/work/moments.npz')
w,b,a=[z[k] for k in ('src_W','src_b','src_A')]
H=st['H']; t=np.column_stack([w,b]); s,Q=np.linalg.eigh(H); R=Q*np.sqrt(np.maximum(s,0))[None,:]
T=t@R
non=set(st['non'].tolist()); groups=[]
while non:
 i=min(non); non.remove(i); g=[i]
 for j in sorted(non):
  co=t[i]@t[j]/np.linalg.norm(t[i])/np.linalg.norm(t[j])
  if abs(co)>.9998: g.append(j)
 for j in g[1:]:non.remove(j)
 groups.append(g)
vs=[]; cs=[]; ids=[]
for g in groups:
 signs=np.sign(t[g]@t[g[0]])
 M=(a[:,g]/2)@(signs[:,None]*T[g])
 u,s,vh=np.linalg.svd(M,full_matrices=False)
 # choose t row by linear combination, rather than inverting H.
 c=u[:,0]*s[0]
 v=(c@(a[:,g]/2) *signs)@t[g]/(c@c)
 if (v@H@t[g[0]])<0:v=-v
 vs.append(v); cs.append(c); ids.append(g)
v=np.array(vs); C=np.array(cs).T
tv=v@R; ns=np.linalg.norm(tv,axis=1); v=v/ns[:,None]; C=C*ns[None,:]; tv=v@R
# Fix arbitrary SVD signs by preserving output column sign and aligned affine tensor.
# Recompute robustly for any sign flip during construction.
for k,g in enumerate(groups):
 signs=np.sign(t[g]@t[g[0]])
 M=(a[:,g]/2)@(signs[:,None]*T[g])
 C[:,k]=M@tv[k]
cross=tv@tv.T
an=np.linalg.norm(C,axis=0); ac=C.T@C/(an[:,None]*an[None,:])
records=[]
for i in range(len(groups)):
 for j in range(i+1,len(groups)):
  rho=abs(cross[i,j])
  M=np.outer(C[:,i],tv[i])+np.outer(C[:,j],tv[j]*np.sign(cross[i,j]))
  sv=np.linalg.svd(M,compute_uv=False)
  # Geometric proxy: rank-one tensor residual plus weighted angular spread.
  ang=np.sqrt(max(0,2*(1-rho)))
  strength=an[i]*an[j]/(an[i]+an[j])
  score=np.hypot(sv[1],strength*ang**1.5)
  records.append((score,i,j,rho,ac[i,j],sv[1],ang,strength))
print('Groups',len(groups))
print('Lowest weight-geometric merge scores:')
for score,i,j,rho,co,res,ang,strength in sorted(records)[:45]:
 print(groups[i],groups[j], 'score',round(score,5),'Wcos',round(rho,5),'Acos',round(co,5),
       'tensor-res',round(res,5),'strength',round(strength,5))
print('Norm C quantiles',np.quantile(an,[0,.1,.5,.9,1]))
np.savez('/work/base_geometry.npz',v=v,C=C,groups=np.array([str(g) for g in groups]),R=R)
