# WHY: Test centered weight-signature transfer and row-mean estimation on held-out surviving rows.
import numpy as np, scipy.linalg as la, json, time
from scipy.spatial.distance import cdist
z=np.load('/work/source_weights.npz')
A,B,C,D=[z[k] for k in ['W1','W2','W3','W4']]
a,b,c=[z[k] for k in ['b1','b2','b3']]
keep=np.setdiff1d(np.arange(16),z['lost_units'].astype(int))
Q,_=np.linalg.qr(np.column_stack([a,np.ones(320),A[:,:48].sum(1),A[:,48:].sum(1)]))
F=np.column_stack([D.T,3*c,np.ones(320)])
U,s,_=la.svd(F,full_matrices=False)
V1=U@((s*s/(s*s+10))[:,None]*(U.T@C))
Vs={'raw':C,'mix':.5*(C+V1),'proj':V1}
T=B[keep]; results=[]; preds=[]
t=time.time()
for vn,V in Vs.items():
  for bs in [.5,1,2,4]:
    for bw in [1,4,16,'linear']:
      for means in ['constant','bias']:
        PS=[]
        for j in keep:
            tr=keep[keep!=j]
            sx=np.std(V[:,tr],axis=0)
            sy=np.std(B[tr],axis=1)
            X=(V[:,tr]-V[:,tr].mean(0))/sx
            Y=(B[tr].T-B[tr].mean(1))/sy
            X=np.column_stack([X,bs*(c-c.mean())/c.std()])
            Y=np.column_stack([Y,bs*(a-a.mean())/a.std()])
            target=V[:,j]-V[:,j].mean()
            scale=np.median(sy/sx)
            if means=='constant':
                mu=B[tr].mean()
            else:
                f=C.T@c
                v=f[tr]-f[tr].mean()
                coef=np.dot(v,B[tr].mean(1)-B[tr].mean())/(v@v+np.var(v)*4)
                mu=B[tr].mean()+coef*(f[j]-f[tr].mean())
            if bw=='linear':
                coef=la.solve(X.T@X+30*np.eye(X.shape[1]),X.T@target,assume_a='pos')
                pred=scale*Y@coef+mu
            else:
                dist=cdist(X,X,'sqeuclidean')
                width=bw*np.median(dist[np.triu_indices(320,1)])
                K=np.exp(-dist/width)
                Kq=np.exp(-cdist(Y,X,'sqeuclidean')/width)
                coef=la.solve(K+np.eye(320),target,assume_a='pos')
                pred=scale*Kq@coef+mu
            PS.append(pred)
        P=np.array(PS)
        mse=np.sum((P-T)**2)/np.sum(T*T)
        pmse=np.sum(((P-T)@Q)**2)/np.sum((T@Q)**2)
        corr=np.corrcoef(P.ravel(),T.ravel())[0,1]
        results.append((float(mse),float(pmse),float(corr),vn,bs,bw,means))
        preds.append(P)
print('elapsed',round(time.time()-t,2))
print('best full weights')
for r in sorted(results)[:10]:print(r)
print('best summaries')
for r in sorted(results,key=lambda v:v[1])[:10]:print(r)
i=min(range(len(results)),key=lambda i:results[i][1])
print('Best summary model, per-unit true/predicted summaries [b1, constant, HRsum, Stepssum]')
for j,t,p in zip(keep,T@Q,preds[i]@Q):print(j,np.round(t,3),np.round(p,3))
np.savez('/work/centered_transfer_cv.npz',**{'p'+str(i):p for i,p in enumerate(preds)})
with open('/work/centered_transfer_results.json','w') as f:json.dump(results,f)
