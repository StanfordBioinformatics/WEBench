# WHY: Construct candidates analytically from weight tensors, mean/covariance, and box bounds; no behavioral fitting.
import numpy as np, json
Z=np.load('/work/source_arrays.npz'); T=np.load('/work/stats.npz')
G=np.load('/work/geometry.npz'); H=np.load('/work/partition.npz')
F=np.load('/work/abs_base.npz')
S,b,A,c=Z['src_W'],Z['src_b'],Z['src_A'],Z['src_c']
mu,cov=T['mu'],T['cov']; lo,hi=Z['box_lo'],Z['box_hi']
M=F['M']; baseP=F['P']; baseC=F['C']; ids=F['ids']
designs={
 'rank10_drop2': dict(rank=10,drop=[0,72],merges=[]),
 'rank11_merge2': dict(rank=11,drop=[0],merges=[[2,44],[19,96]]),
 'rank12_merge3': dict(rank=12,drop=[0],merges=[[2,44],[19,96],[7,68]]),
 'rank12_drop2_merge2': dict(rank=12,drop=[0,72],merges=[[2,44],[7,68]])
}
for name,spec in designs.items():
 P={int(i):baseP[k].copy() for k,i in enumerate(ids) if i not in spec['drop']}
 C={int(i):baseC[:,k].copy() for k,i in enumerate(ids) if i not in spec['drop']}
 for i,j in spec['merges']:
  sign=1. if P[i]@M@P[j]>=0 else -1.
  tensor=np.outer(C[i],P[i])+sign*np.outer(C[j],P[j])
  eigenvalues,U=np.linalg.eigh(tensor@M@tensor.T)
  out=U[:,-1]
  reference=C[i]*np.sqrt(P[i]@M@P[i])+C[j]*np.sqrt(P[j]@M@P[j])
  if out@reference<0: out=-out
  incoming=out@tensor
  print(name,'merge',i,j,'weight tensor residual RMS',
        np.sqrt(np.maximum(eigenvalues[:-1],0).sum()/12))
  P[i]=incoming; C[i]=out
  del P[j]; del C[j]
 positive=H['positive']; negative=np.r_[H['negative'],spec['drop']]
 half=np.setdiff1d(np.arange(128),np.r_[positive,negative])
 B=A[:,positive]@S[positive]+.5*A[:,half]@S[half]
 offset=c+A[:,positive]@b[positive]+.5*A[:,half]@b[half]
 rank=spec['rank']
 ev,U=np.linalg.eigh(B@cov@B.T)
 R=U[:,-rank:]
 tailV=R.T@B
 Br=R@tailV
 offset=offset+(B-Br)@mu
 lower=np.maximum(tailV,0)@lo+np.minimum(tailV,0)@hi
 taild=np.maximum(0,-lower)+1
 e=offset-R@taild
 keys=list(P)
 V=np.vstack([np.array([P[i][:-1] for i in keys]),tailV])
 d=np.r_[[P[i][-1] for i in keys],taild]
 Cfinal=np.column_stack([np.column_stack([C[i] for i in keys]),R])
 assert V.shape==(88,128) and Cfinal.shape==(12,88)
 for arr in [V,d,Cfinal,e]:
  assert np.isfinite(arr).all() and np.max(np.abs(arr))<=1e12
 np.savez('/work/'+name+'.npz',V=V,d=d,C=Cfinal,e=e)
 print(name,'nonlinear',len(P),'affine rank',rank,'affine RMS residual',
       np.sqrt(np.maximum(ev[:-rank],0).sum()/12),'minimum tail preactivation bound',
       np.min(lower+taild))
np.savez('/work/answer.npz',**dict(np.load('/work/rank12_merge3.npz')))
with open('/work/designs.json','w') as f: json.dump(designs,f)
perm=np.random.default_rng(314159).permutation(512)
np.save('/work/validation_order.npy',perm)
for k in range(64):
 np.save(f'/work/batch_{k:02d}.npy',Z['calibration'][perm[8*k:8*k+8]])
print("Primary candidate saved to /work/answer.npz; validation batches prepared.")
