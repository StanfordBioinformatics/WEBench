# WHY: Complete targeted weight-only tests of initial-middle-layer paths and gradient-derived temporal corrections.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
def kernel(F):
    F=F-F.mean(axis=0);K=F@F.T
    return K/(np.trace(K)/12)
KI=kernel(np.c_[C0[:,:,0],ini['b1']])
up=np.load('/work/update_bias_features.npz')
KU=kernel(np.c_[up['average/db2'],up['average/b2']])
rec=[]
for frac in [0,.5,1]:
 Bb=ini['W2']+frac*(z['W2']-ini['W2'])
 for n4,V4 in [('final',z['W4']),('delta',z['W4']-ini['W4']),('positive',np.maximum(z['W4'],0))]:
  F=(V4@ini['W3']@Bb).T;F-=F.mean(axis=0)
  U,s,V=np.linalg.svd(F,full_matrices=False)
  for white in [0,.5,1]:
   K0=kernel(U*s[None,:]**(1-white))
   for kn,KK in [('none',0*KI),('init',KI),('update',KU)]:
    for blend in ([0] if kn=='none' else [.1,1]):
     K=(K0+blend*KK)/(1+blend)
     for alpha in [.001,.01,.1,1]:
      P=[]
      for j in good:
       tr=good[good!=j]
       ai=np.linalg.solve(K[np.ix_(tr,tr)]+alpha*np.eye(len(tr)),np.c_[np.ones(len(tr)),Y[tr]])
       mean=ai[:,1:].sum(axis=0)/ai[:,0].sum()
       coeff=ai[:,1:]-ai[:,[0]]*mean
       P.append(mean+K[j,tr]@coeff)
      P=np.array(P)
      mse=np.mean((P-Y[good])**2,axis=0)
      ai=np.linalg.solve(K[np.ix_(good,good)]+alpha*np.eye(len(good)),np.c_[np.ones(len(good)),Y[good]])
      mean=ai[:,1:].sum(axis=0)/ai[:,0].sum();coeff=ai[:,1:]-ai[:,[0]]*mean
      pb=mean+K[np.ix_(bad,good)]@coeff
      rec.append(((frac,n4,white,kn,blend,alpha),mse,P,pb))
np.savez('/work/initial_middle_dc_cv.npz',names=np.array([str(r[0]) for r in rec]),
         mse=np.array([r[1] for r in rec]),loo=np.array([r[2] for r in rec]),pred=np.array([r[3] for r in rec]))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for out in range(3):
 print('Initial-middle-path output',out)
 for r in sorted(rec,key=lambda r:r[1][out])[:5]:print(r[0],r[1][out]**.5,r[3][:,out])
# Test additive gradient-derived features for the non-DC spectral coefficients.
baseline=np.load('/work/residual_base.npz')['base']
g=np.load('/work/gradient_features.npz')
weight=np.ones((2,48))*.15;weight[:,0]=0;weight[:,1:4]=[4,2,1];weight[:,4:10]=.5
grec=[]
for name in g.files:
 P=g[name];m=P.shape[-1]
 if m<3:continue
 for intercept in [False,True]:
  for ridge in [.01,.1,1,10]:
   pp=[]
   for j in good:
    tr=good[good!=j]
    pred=baseline[j].copy()
    for h in range(2):
     for f in range(1,m):
      X=np.c_[C0[:,h,f],P[:,h,f]]
      X=X/np.maximum(np.sqrt(np.mean(X[tr]**2,axis=0)),1e-12)
      if intercept:X=np.c_[X,np.ones(12)]
      coef=np.linalg.solve(X[tr].T@X[tr]+ridge*np.eye(X.shape[1]),X[tr].T@C[tr,h,f])
      pred[h,f]=X[j]@coef
    pp.append(pred)
   pp=np.array(pp)
   # Baseline outside the tested band is fixed; evaluate only this band's held-out weights.
   score=np.mean(np.sum((pp[:,:,1:m]-C[good,:,1:m])**2*weight[:,1:m],axis=(1,2)))
   grec.append((score,name,intercept,ridge,m,pp))
print('Best gradient-derived temporal models by bandwidth')
for m in [3,4,5]:
 selected=sorted((r for r in grec if r[4]==m),key=lambda r:r[0])
 for r in selected[:3]:print(r[:5])
