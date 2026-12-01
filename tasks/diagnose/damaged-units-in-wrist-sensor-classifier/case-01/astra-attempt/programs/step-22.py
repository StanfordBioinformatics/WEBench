# WHY: Test whether initialization-aware downstream weight paths improve prediction of missing temporal weight coefficients.
exec(open('/work/temporal_helpers.py').read())
B=z['W2'];B0=ini['W2'];D=B-B0
R=np.linalg.pinv(B)@B0
R=R/np.sqrt(np.outer(np.diag(B0.T@B0),np.diag(B0.T@B0)))
R-=np.diag(np.diag(R));R=R/np.sqrt(np.mean(R**2))*.1
C0=np.einsum('jk,kcf->jcf',np.eye(12)+.75*R,C0)
cache={}
def base(tr):
    key=tuple(sorted(tr))
    if key not in cache:cache[key]=spectral(np.array(key),.1,False,False,.5)
    return cache[key]
folds=[]
for j in good:
    tr=good[good!=j]
    P0=base(tr)
    E=np.array([C[k]-base(tr[tr!=k])[k] for k in tr]).reshape(len(tr),-1)
    folds.append((j,tr,P0,E))
features={}
for frac in [0,.5,1]:
 Bb=B0+frac*D
 for n4,V4 in [('final',z['W4']),('delta',z['W4']-ini['W4'])]:
  V4=V4-V4.mean(axis=0)
  for n3,V3 in [('final',z['W3']),('delta',z['W3']-ini['W3']),('initial',ini['W3']),('negative',np.minimum(z['W3'],0))]:
   features[str((frac,n4,n3))]=(V4@V3@Bb).T
records=[]
for name,F in features.items():
 F=F-F.mean(axis=0)
 U,s,V=np.linalg.svd(F,full_matrices=False)
 for remove in [0,1,2]:
  for whitening in [0,.5,1]:
   ff=U[:,remove:]*s[None,remove:]**(1-whitening)
   K=ff@ff.T;K/=np.trace(K)/12
   for alpha in [.01,.1,1,10]:
    for strength in [.25,.5,1]:
     pp=[]
     for j,tr,P0,E in folds:
      coeff=np.linalg.solve(K[np.ix_(tr,tr)]+alpha*np.eye(len(tr)),E)
      P=P0[j]+strength*(K[j,tr]@coeff).reshape(2,48)
      pp.append(P)
     pp=np.array(pp)
     err=np.mean(np.sum((pp-C[good])**2*weight,axis=(1,2)))
     records.append((err,(name,remove,whitening,alpha,strength),pp))
records.sort(key=lambda r:r[0])
print('Best initialization-path temporal corrections')
for r in records[:20]:print(r[:2])
print('Best per-row low-mode RMSE',np.c_[good,np.sqrt(np.mean((records[0][2][:,:,1:4]-C[good,:,1:4])**2,axis=(1,2)))])
np.savez('/work/initpath_temporal_cv.npz',scores=np.array([r[0] for r in records]),
         names=np.array([str(r[1]) for r in records]),preds=np.array([r[2] for r in records]))
np.savez('/work/initpath_temporal_features.npz',**features)
