# WHY: Test downstream-weight kernel corrections to spectral weight estimates, with nested held-out weight validation.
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
    # Cross-fitted residual targets: all are stored healthy weight coefficients.
    E=np.array([C[k]-base(tr[tr!=k])[k] for k in tr]).reshape(len(tr),-1)
    folds.append((j,tr,P0,E))
features={
 'B':B.T,'dB':D.T,'W3B':(z['W3']@B).T,
 'T':((z['W4']-z['W4'].mean(axis=0))@z['W3']@B).T,
 'dT':((z['W4']-ini['W4'])@(z['W3']-ini['W3'])@B).T,
 'positive':(z['W4']@np.maximum(z['W3'],0)@B).T,
 'init_low':C0[:,:,1:8].reshape(12,-1),
 'init_DC':np.c_[C0[:,:,0],ini['b1']],
}
records=[]
for name,F in features.items():
 F=F-F.mean(axis=0)
 U,s,V=np.linalg.svd(F,full_matrices=False)
 for remove in [0,1,2,3]:
  for whitening in [0,.5,1]:
   ff=U[:,remove:]*s[None,remove:]**(1-whitening)
   K=ff@ff.T;K/=np.trace(K)/12
   for alpha in [.01,.1,1,10,100]:
    for intercept in [False,True]:
     for strength in [.25,.5,1]:
      pp=[]
      for j,tr,P0,E in folds:
       A=K[np.ix_(tr,tr)]+alpha*np.eye(len(tr))
       if intercept:
        ai=np.linalg.solve(A,np.c_[np.ones(len(tr)),E])
        mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
        coeff=ai[:,1:]-ai[:,[0]]*mean
       else:
        mean=np.zeros(96);coeff=np.linalg.solve(A,E)
       correction=(mean+K[j,tr]@coeff).reshape(2,48)
       P=P0[j]+strength*correction
       pp.append(P)
      pp=np.array(pp)
      err=np.mean(np.sum((pp-C[good])**2*weight,axis=(1,2)))
      records.append((err,(name,remove,whitening,alpha,intercept,strength),pp))
records.sort(key=lambda r:r[0])
print('Best residual weight-prediction models')
for r in records[:20]:print(r[:2])
print('Best per-row low-mode RMSE',np.c_[good,np.sqrt(np.mean((records[0][2][:,:,1:4]-C[good,:,1:4])**2,axis=(1,2)))])
np.savez('/work/residual_cv.npz',scores=np.array([r[0] for r in records]),names=np.array([str(r[1]) for r in records]),preds=np.array([r[2] for r in records]))
np.savez('/work/residual_features.npz',**features)
# Save base and cross-fitted weight residuals for constructing a selected repair.
P0=base(good)
E=np.array([C[k]-base(good[good!=k])[k] for k in good]).reshape(len(good),-1)
np.savez('/work/residual_base.npz',base=P0,E=E)
