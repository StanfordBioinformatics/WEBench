# WHY: Examine affine ranks and weight-only redundancy after separating near-cancelling and large-bias units.
import numpy as np
z=np.load('/work/source_arrays.npz'); m=np.load('/work/moments.npz')
w,b,a,c=[z[k] for k in ('src_W','src_b','src_A','src_c')]
mu,cov=m['mu'],m['cov']
wn=np.linalg.norm(w,axis=1)
active=np.flatnonzero(b/wn>1)
dead=np.array([1,9,40,88])
cancel=np.array([26,41,37,105,45,78])
non=np.setdiff1d(np.arange(128),np.r_[active,dead,cancel])
s,Q=np.linalg.eigh(cov); root=Q*np.sqrt(np.maximum(s,0))[None,:]
print('large bias',active,'remaining',len(non))
for name,L in [
 ('full-half',a@w/2),
 ('active-linear rest-half',a@w/2+a[:,active]@w[active]/2),
 ('active-linear excl.dead/cancel',a[:,non]@w[non]/2+a[:,active]@w[active]),
 ('nonlinear-half',a[:,non]@w[non]/2),
 ('active',a[:,active]@w[active])]:
 print(name)
 print('euclidean',np.round(np.linalg.svd(L,compute_uv=False),7))
 print('covariance',np.round(np.linalg.svd(L@root,compute_uv=False),7))
 print('frobenius',np.linalg.norm(L@root))
print('active W cos')
wa=w[active]/wn[active,None]
print(np.round(wa@wa.T,3))
# Homogeneous weights of nontrivial units and nearest geometry under feature moments.
H=np.zeros((129,129)); H[:128,:128]=cov+np.outer(mu,mu); H[:128,128]=mu; H[128,:128]=mu; H[-1,-1]=1
t=np.column_stack([w,b]); gram=t@H@t.T
norm=np.sqrt(np.diag(gram)); cor=gram/(norm[:,None]*norm[None,:]); np.fill_diagonal(cor,0)
print('Top moment-weighted pairs not parallel in Euclidean weights:')
eu=t@t.T/np.linalg.norm(t,axis=1)[:,None]/np.linalg.norm(t,axis=1)[None,:]
pairs=[]
for i in non:
 for j in non:
  if i<j and abs(eu[i,j])<.99: pairs.append((abs(cor[i,j]),int(i),int(j),float(cor[i,j])))
print(sorted(pairs,reverse=True)[:30])
np.savez('/work/structure.npz',active=active,dead=dead,cancel=cancel,non=non,root=root,H=H)
