# WHY: Validate Gram-constrained row completion using only surviving weight tensors.
import numpy as np, scipy.linalg as la, json, time
from scipy.spatial.distance import cdist
z=np.load('/work/source_weights.npz')
A,B,C,D=[z[k] for k in ['W1','W2','W3','W4']]
a,c=z['b1'],z['b3']
keep=np.setdiff1d(np.arange(16),z['lost_units'].astype(int))
Q,_=la.qr(np.column_stack([a,np.ones(320),A[:,:48].sum(1),A[:,48:].sum(1)]),mode='economic')
T=B[keep]
cent=np.eye(320)-np.ones((320,320))/320
Ks={'identity':np.eye(320)}
for bs in [0,1,3]:
    F=np.column_stack([A,bs*a])
    N=np.linalg.norm(F,axis=1)
    S=(F@F.T)/np.outer(N,N)
    for name,K in [('linear',F@F.T),('poly2',(1+S)**2),('poly4',(1+S)**4),
                   ('rbf',np.exp(2*S))]:
        K=cent@K@cent
        K=K/(np.trace(K)/320)
        for mix in [0,.3,1]:
            Ks[f'{name}_b{bs}_m{mix}']=K+mix*np.eye(320)
Fs=np.column_stack([a,A[:,:48].sum(1),A[:,48:].sum(1),
                   np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1)])
Fs=(Fs-Fs.mean(0))/Fs.std(0)
for bw in [1,4,16]:
    K=np.exp(-cdist(Fs,Fs,'sqeuclidean')/bw); K=cent@K@cent
    K=K/(np.trace(K)/320)
    for mix in [0,.3,1]:Ks[f'summary_b{bw}_m{mix}']=K+mix*np.eye(320)
H0=(C-C.mean(0)).T@(C-C.mean(0))
F=np.column_stack([D.T,3*c,np.ones(320)]); U,s,_=la.svd(F,full_matrices=False)
V=U@((s*s/(s*s+10))[:,None]*(U.T@C))
H1=(V-V.mean(0)).T@(V-V.mean(0))
Hs={'raw':H0,'mix':.5*H0+.5*H1,'proj':H1}
q=a-a.mean(); qnorm=np.linalg.norm(q); q=q/qnorm
outbias=C.T@(c-c.mean())
results=[]; predictions=[];t=time.time()
for hn,H in Hs.items():
  for anchor in [False,True]:
    folds=[]
    for j in keep:
      tr=keep[keep!=j]
      Bt=B[tr]-B[tr].mean(1)[:,None]
      G=Bt@Bt.T; it=np.triu_indices(len(tr),1)
      hf=H[np.ix_(tr,tr)][it]
      coeff=np.linalg.lstsq(np.column_stack([hf,np.ones(len(hf))]),G[it],rcond=None)[0]
      g=coeff[0]*H[j,tr]+coeff[1]
      M=Bt
      if anchor:
        val=Bt@q
        v=outbias[tr]
        coef=np.linalg.lstsq(np.column_stack([v,np.ones(len(v))]),val,rcond=None)[0]
        g=np.r_[g,coef[0]*outbias[j]+coef[1]]
        M=np.vstack([Bt,q])
      folds.append((M,g,B[tr].mean()))
    for kn,K in Ks.items():
      for ridge in [.03,.3,3,30]:
        PS=[]
        for M,g,mu in folds:
          MK=M@K
          pred=la.solve(MK@M.T+ridge*np.eye(len(M)),g,assume_a='pos')@MK+mu
          PS.append(pred)
        P=np.array(PS)
        mse=np.sum((P-T)**2)/np.sum(T*T)
        pmse=np.sum(((P-T)@Q)**2)/np.sum((T@Q)**2)
        corr=np.corrcoef(P.ravel(),T.ravel())[0,1]
        results.append((float(mse),float(pmse),float(corr),hn,anchor,kn,ridge))
        predictions.append(P)
print('elapsed',round(time.time()-t,2))
print('best full weights')
for r in sorted(results)[:15]:print(r)
print('best summaries')
for r in sorted(results,key=lambda r:r[1])[:15]:print(r)
np.savez('/work/gram_cv.npz',**{'p'+str(i):p for i,p in enumerate(predictions)})
with open('/work/gram_results.json','w') as f:json.dump(results,f)
np.savez('/work/incoming_kernels.npz',**Ks)
