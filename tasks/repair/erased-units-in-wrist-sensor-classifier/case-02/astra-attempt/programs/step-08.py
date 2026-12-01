# WHY: Cross-validate nonlinear interpolation between weight signatures using held-out weight entries only.
import numpy as np, scipy.linalg as la, time, json
from scipy.spatial.distance import cdist
z=np.load('/work/source_weights.npz')
A,B,C,D=[z[k] for k in ['W1','W2','W3','W4']]
a,b,c=[z[k] for k in ['b1','b2','b3']]
keep=np.setdiff1d(np.arange(16),z['lost_units'].astype(int))
F=np.column_stack([A, a, np.ones(320)/np.sqrt(320)])
# Orthonormal weight-derived directions, plus bias/constant/temporal-mean directions.
Q,_=np.linalg.qr(np.column_stack([a,np.ones(320),A[:,:48].sum(1),A[:,48:].sum(1)]))
T=B[keep]
Fc=np.column_stack([D.T,3*c,np.ones(320)])
U,s,_=la.svd(Fc,full_matrices=False)
Cs={'raw':C}
for lam in [1,10,30]:
    Cs['proj'+str(lam)]=U@((s*s/(s*s+lam))[:,None]*(U.T@C))
Cs['mix10']=.5*C+.5*Cs['proj10']
results=[]; bestpred={}
t=time.time()
for cname,V in Cs.items():
  for bs in [0,.5,1,2]:
    for bw in [.5,1,2,4]:
      preds={r:[] for r in [.01,.1,1]}
      for j in keep:
        tr=keep[keep!=j]
        scale=np.sqrt(np.mean(B[tr]**2)/np.mean(V[:,tr]**2))
        X=np.column_stack([scale*V[:,tr],bs*c])
        Y=np.column_stack([B[tr].T,bs*a])
        dist=cdist(X,X,'sqeuclidean')
        width=bw*np.median(dist[np.triu_indices(320,1)])
        K=np.exp(-dist/width)
        Kq=np.exp(-cdist(Y,X,'sqeuclidean')/width)
        eig,E=la.eigh(K,check_finite=False)
        rhs=E.T@(scale*V[:,j])
        for ridge in preds:
            pred=Kq@(E@(rhs/(eig+ridge)))
            preds[ridge].append(pred)
      for ridge,ps in preds.items():
        P=np.array(ps)
        mse=np.sum((P-T)**2)/np.sum(T*T)
        pmse=np.sum(((P-T)@Q)**2)/np.sum((T@Q)**2)
        corr=np.corrcoef(P.ravel(),T.ravel())[0,1]
        results.append((float(mse),float(pmse),float(corr),cname,bs,bw,ridge))
        bestpred[(cname,bs,bw,ridge)]=P
print('elapsed',round(time.time()-t,2))
print('Best full-weight MSE')
for r in sorted(results)[:15]:print(r)
print('Best parameter-summary MSE')
for r in sorted(results,key=lambda r:r[1])[:15]:print(r)
np.savez('/work/transfer_cv.npz',results=np.array(results,dtype=str),
         **{'p'+str(i):bestpred[tuple(r[3:])] for i,r in enumerate(results)})
with open('/work/transfer_results.json','w') as f:json.dump(results,f)
