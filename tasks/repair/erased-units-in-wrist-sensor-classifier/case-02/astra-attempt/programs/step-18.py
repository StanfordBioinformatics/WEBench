# WHY: Compare reconstructions under nonlinear kernels of first-layer parameter rows, not network activations.
import sys,json,numpy as np, scipy.linalg as la
sys.path.insert(0,'/work')
import repair_design as r
A,B,a,C,c=r.A,r.B,r.a,r.C,r.c
keep=r.keep;T=B[keep]
center=np.eye(320)-np.ones((320,320))/320
kernels={};metrics={}
for block in [1,6,48]:
 for bs in [1,3]:
    F=np.column_stack([A[:,:48].reshape(320,48//block,block).mean(2)*np.sqrt(block),
                       A[:,48:].reshape(320,48//block,block).mean(2)*np.sqrt(block),bs*a])
    norm=np.linalg.norm(F,axis=1)
    S=np.clip((F@F.T)/np.outer(norm,norm),-1,1)
    K=np.outer(norm,norm)*(np.sqrt(np.maximum(1-S*S,0))+(np.pi-np.arccos(S))*S)/(2*np.pi)
    key=f'arc_pool{block}_bias{bs}'
    metrics[key]=K/np.trace(K)
    K=center@K@center
    K/=np.trace(K)/320
    kernels[key]=K
Hs={}
for name,V in [('raw',C),('mix',.5*(C+r.V)),('proj',r.V)]:
    Hs[name]=(V-V.mean(0)).T@(V-V.mean(0))
records=json.load(open('/work/nonlinear_denoiser_results.json'))
i=next(i for i,v in enumerate(records) if v[3:]==[2,'exp3',1,0])
V=np.load('/work/nonlinear_denoisers.npz')['v'+str(i)]
Hs['nonlinear']=(V-V.mean(0)).T@(V-V.mean(0))
def metric(P,K):
    E=P-T
    return np.sum((E@K)*E)/np.sum((T@K)*T)
results=[];predictions=[]
for hn,H in Hs.items():
 folds=[]
 for j in keep:
    tr=keep[keep!=j];Bt=B[tr]-B[tr].mean(1)[:,None]
    G=Bt@Bt.T;ii=np.triu_indices(len(tr),1)
    co=np.linalg.lstsq(np.column_stack([H[np.ix_(tr,tr)][ii],np.ones(len(ii[0]))]),G[ii],rcond=None)[0]
    g=co[0]*H[j,tr]+co[1]
    q=a-a.mean();q/=np.linalg.norm(q)
    u=C.T@(c-c.mean())
    co=np.linalg.lstsq(np.column_stack([u[tr],np.ones(len(tr))]),Bt@q,rcond=None)[0]
    g=np.r_[g,co[0]*u[j]+co[1]];M=np.vstack([Bt,q])
    folds.append((M,g,B[tr].mean()))
 for kn,K0 in kernels.items():
  for identity in [0,1]:
   K=K0+identity*np.eye(320)
   for ridge in [.3,3,30]:
    PS=[]
    for M,g,mu in folds:
        MK=M@K
        PS.append(la.solve(MK@M.T+ridge*np.eye(len(M)),g,assume_a='pos')@MK+mu)
    P=np.array(PS)
    em=np.array([metric(P,Km) for Km in metrics.values()])
    mse=np.sum((P-T)**2)/np.sum(T*T)
    results.append((float(mse),float(em.mean()),hn,kn,identity,ridge,em.tolist()))
    predictions.append(P)
print('best full-weight error')
for v in sorted(results)[:6]:print(v[:6])
print('best averaged parameter-kernel error')
for v in sorted(results,key=lambda v:v[1])[:10]:print(v[:6])
cv=np.load('/work/final_weight_validation.npz')['predicted']
print('current candidate weight-validation metric errors:',
      {k:round(float(metric(cv,K)),4) for k,K in metrics.items()})
print('current metric average',np.mean([metric(cv,K) for K in metrics.values()]))
np.savez('/work/arc_kernels.npz',**kernels)
np.savez('/work/arc_metrics.npz',**metrics)
np.savez('/work/arc_cv.npz',**{'p'+str(i):p for i,p in enumerate(predictions)})
with open('/work/arc_results.json','w') as f:json.dump(results,f)
