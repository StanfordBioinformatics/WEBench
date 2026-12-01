# WHY: Test algebraic, initialization-corrected filter transformations using parameter-only leave-one-row-out prediction.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
g=np.array([0,1,3,4,5,7,8,9,11])
A0=I['W1'];B0=I['W2'];B=S['W2'];dB=B-B0
F=dct(S['W1'].reshape(12,2,48),norm='ortho',axis=2)
F0=dct(A0.reshape(12,2,48),norm='ortho',axis=2)
D=S['W4']-I['W4'];D-=D.mean(0)
T=D@S['W3']@B
Tm=D@S['W3']@((B+B0)/2)
w3=np.linalg.norm(S['W4']-I['W4'],axis=0);w3/=np.median(w3)
Tw=(D*w3)@S['W3']@((B+B0)/2)
M=B0.T@dB;G0=A0@A0.T;GB=B0.T@B0
R={'identity':np.eye(12),'Tfull':T.T@T,'Tmid':Tm.T@Tm,'Tweighted':Tw.T@Tw,
   'M':M,'Mt':M.T,'dBgram':dB.T@dB,'Bgram':B.T@B,
   'MinvA':M@np.linalg.inv(G0),'MtinvA':M.T@np.linalg.inv(G0),
   'MinvB':M@np.linalg.inv(GB),'invBM':np.linalg.solve(GB,M)}
ev,U=np.linalg.eigh(Tm.T@Tm)
for p in [.25,.5,2]:
    R['Tpower'+str(p)]=(U*np.maximum(ev,0)**p)@U.T
for r in [1,2,3,4,6]:
    R['Tproj'+str(r)]=U[:,-r:]@U[:,-r:].T
for n in list(R):R[n]/=np.linalg.norm(R[n])/np.sqrt(12)
RF={k:np.einsum('ij,jck->ick',v,F0) for k,v in R.items()}
sets=[
 ['identity','Tfull','M'],
 ['identity','Tmid','M'],
 ['identity','Tweighted','M'],
 ['identity','Tmid','MinvA'],
 ['identity','Tmid','MinvB'],
 ['identity','Tmid','invBM'],
 ['identity','Tmid','M','Mt','MinvA','MtinvA'],
 ['identity','Tmid','M','Tpower0.25','Tpower0.5','Tpower2'],
 ['identity','M','Tproj1','Tproj2','Tproj3','Tproj4','Tproj6'],
 list(R),
]
records=[];predictions=[]
for si,names in enumerate(sets):
 for ridge in [.0001,.001,.01,.1,1,10]:
  P=np.zeros_like(F)
  for j in g:
   gg=g[g!=j]
   for band in [list(range(1,8)),list(range(8,48))]:
    for c in range(2):
     X=np.stack([RF[n][gg][:,c,band].ravel() for n in names],1)
     xt=np.stack([RF[n][j,c,band] for n in names],1)
     y=F[gg][:,c,band].ravel()
     scale=np.sqrt(np.mean(X**2,axis=0)+1e-8);X/=scale;xt/=scale
     co=np.linalg.solve(X.T@X+ridge*len(y)*np.eye(len(names)),X.T@y)
     P[j,c,band]=xt@co
  e=P[g,:,1:]-F[g,:,1:]
  records.append((np.mean(np.sum(e**2,axis=(1,2))),si,ridge));predictions.append(P)
print('best temporal coefficient predictors')
for ix in np.argsort(np.array(records)[:,0])[:20]:print(records[ix],sets[records[ix][1]])
np.savez('/work/expanded_spectral_features.npz',F=F,F0=F0,**RF)
np.save('/work/expanded_spectral_sets.npy',np.array(sets,dtype=object),allow_pickle=True)
np.save('/work/expanded_spectral_records.npy',np.array(records))
np.save('/work/expanded_spectral_predictions.npy',np.array(predictions))
