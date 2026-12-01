# WHY: Compare nonlinear parameter-kernel denoisers for W3; no network inputs are evaluated.
import numpy as np, scipy.linalg as la, json
from scipy.spatial.distance import cdist
z=np.load('/work/source_weights.npz')
A,B,C,D=[z[k] for k in ['W1','W2','W3','W4']]
a,c=z['b1'],z['b3']
keep=np.setdiff1d(np.arange(16),z['lost_units'].astype(int))
G=B@B.T;ix=np.triu_indices(len(keep),1);y=G[np.ix_(keep,keep)][ix]
Q=np.load('/work/extended_features.npz')['Q']
results=[];Vs=[];Ps=[]
for bs in [.5,2,5]:
 F=np.column_stack([D.T,bs*c,np.ones(320)*.1])
 N=np.linalg.norm(F,axis=1);S=F@F.T/np.outer(N,N)
 for kind in ['linear','poly2','poly4','exp1','exp3']:
  if kind=='linear':K=F@F.T
  elif kind=='poly2':K=(1+S)**2
  elif kind=='poly4':K=(1+S)**4
  elif kind=='exp1':K=np.exp(S)
  else:K=np.exp(3*S)
  K=K/(np.trace(K)/320)
  ev,U=la.eigh(K)
  for reg in [.1,1,10,100]:
   V=U@((ev/(ev+reg))[:,None]*(U.T@C))
   for mix in [0,.5]:
    Vt=mix*C+(1-mix)*V
    H=Vt.T@Vt
    cor=np.corrcoef(H[np.ix_(keep,keep)][ix],y)[0,1]
    pred=[]
    for j in keep:
     tr=keep[keep!=j]
     sx=Vt[:,tr].std(0);sy=B[tr].std(1)
     X=np.column_stack([(Vt[:,tr]-Vt[:,tr].mean(0))/sx,(c-c.mean())/c.std()])
     Y=np.column_stack([(B[tr].T-B[tr].mean(1))/sy,(a-a.mean())/a.std()])
     # Linear signature transfer is cheap and stable for comparing denoisers.
     target=Vt[:,j]-Vt[:,j].mean()
     coef=la.solve(X.T@X+30*np.eye(X.shape[1]),X.T@target,assume_a='pos')
     pred.append(np.median(sy/sx)*Y@coef+B[tr].mean())
    P=np.array(pred);T=B[keep]
    mse=np.sum((P-T)**2)/np.sum(T*T)
    pmse=np.sum(((P-T)@Q)**2)/np.sum((T@Q)**2)
    results.append((float(mse),float(pmse),float(cor),bs,kind,reg,mix))
    Vs.append(Vt);Ps.append(P)
print('best transfer errors')
for r in sorted(results)[:12]:print(r)
print('best direction errors')
for r in sorted(results,key=lambda x:x[1])[:12]:print(r)
print('best Gram correlation')
for r in sorted(results,key=lambda x:-x[2])[:8]:print(r)
np.savez('/work/nonlinear_denoisers.npz',**{'v'+str(i):v for i,v in enumerate(Vs)})
np.savez('/work/nonlinear_denoiser_cv.npz',**{'p'+str(i):p for i,p in enumerate(Ps)})
with open('/work/nonlinear_denoiser_results.json','w') as f:json.dump(results,f)
