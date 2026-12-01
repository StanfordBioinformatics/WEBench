# WHY: Test a norm-based amplitude correction using first-layer weight norms and held-out W2 weights.
import numpy as np, scipy.linalg as la, json
from scipy.spatial.distance import cdist
z=np.load('/work/source_weights.npz')
A,B,C,D=[z[k] for k in ['W1','W2','W3','W4']]
a,c=z['b1'],z['b3']
keep=np.setdiff1d(np.arange(16),z['lost_units'].astype(int))
F=np.column_stack([D.T,3*c,np.ones(320)]);U,s,_=la.svd(F,full_matrices=False)
V=.5*C+.5*U@((s*s/(s*s+10))[:,None]*(U.T@C))
Q=np.load('/work/extended_features.npz')['Q']
def reconstruct(tr,targets):
    sx=np.std(V[:,tr],0);sy=np.std(B[tr],1)
    X=np.column_stack([(V[:,tr]-V[:,tr].mean(0))/sx,(c-c.mean())/c.std()])
    Y=np.column_stack([(B[tr].T-B[tr].mean(1))/sy,(a-a.mean())/a.std()])
    dist=cdist(X,X,'sqeuclidean');width=16*np.median(dist[np.triu_indices(320,1)])
    K=np.exp(-dist/width);Kq=np.exp(-cdist(Y,X,'sqeuclidean')/width)
    coef=la.solve(K+np.eye(320),V[:,targets]-V[:,targets].mean(0),assume_a='pos')
    return (np.median(sy/sx)*Kq@coef+B[tr].mean()).T
X=np.column_stack([np.ones(320),np.sum(A*A,1),a*a,np.sum(abs(A),1),np.abs(a),
                   np.sum(A[:,:48]**2,1),np.sum(A[:,48:]**2,1)])
folds=[]
for j in keep:
    tr=keep[keep!=j];unknown=np.setdiff1d(np.arange(16),tr)
    P=reconstruct(tr,unknown)
    y=np.sum(B[tr]**2,0)
    folds.append((j,tr,unknown,P,y))
results=[];predictions=[]
for cols in [[0,1],[0,1,2],[0,3],[0,1,2,4],[0,5,6,2]]:
  for strength in [0,.25,.5,1,2,4]:
    for expo in [.5,1]:
      PS=[]
      for j,tr,unknown,P,y in folds:
        coef=np.linalg.lstsq(X[:,cols],y,rcond=None)[0]
        estimate=X[:,cols]@coef*16/len(tr)
        r2=np.maximum(estimate-y,0)
        variance=np.mean(B[tr]**2)
        # Smooth energy ratio; exponent controls how strongly it changes the conditional mean.
        factor=((r2+strength*len(unknown)*variance)/
                (len(unknown)*variance*(1+strength)))**expo
        factor=np.clip(factor,.25,3)
        PS.append(P[np.flatnonzero(unknown==j)[0]]*factor)
      P=np.array(PS);T=B[keep]
      mse=np.sum((P-T)**2)/np.sum(T*T)
      pmse=np.sum(((P-T)@Q)**2)/np.sum((T@Q)**2)
      results.append((float(mse),float(pmse),cols,strength,expo))
      predictions.append(P)
print('best norm corrections')
for r in sorted(results)[:10]:print(r)
print('best summary corrections')
for r in sorted(results,key=lambda r:r[1])[:10]:print(r)
np.savez('/work/norm_cv.npz',**{'p'+str(i):p for i,p in enumerate(predictions)})
with open('/work/norm_results.json','w') as f:json.dump(results,f)
np.savez('/work/base_completion.npz',W2_rows=reconstruct(keep,z['lost_units'].astype(int)))
