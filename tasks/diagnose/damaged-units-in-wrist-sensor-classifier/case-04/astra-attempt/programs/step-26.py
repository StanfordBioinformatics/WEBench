# WHY: Test deeper-layer parameter-change products suggested by the bias reconstruction; targets remain intact weight coefficients.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
ES=np.load('/work/expanded_spectral_features.npz')
g=np.array([0,1,3,4,5,7,8,9,11])
B0=I['W2'];C0=I['W3'];D0=I['W4']
B=S['W2'];C=S['W3'];D=S['W4'];dC=C-C0;dD=D-D0
A0=I['W1'];F=dct(S['W1'].reshape(12,2,48),norm='ortho',axis=2);F0=dct(A0.reshape(12,2,48),norm='ortho',axis=2)
GB=B0.T@B0;GA=A0@A0.T;invB=np.linalg.inv(GB);invA=np.linalg.inv(GA)
R={}
for bc,Bback in [('B0',B0),('Bm',(B+B0)/2),('B',B)]:
 for cc,Cback in [('C0',C0),('Cm',(C+C0)/2),('C',C)]:
    r=Bback.T@Cback.T@dC@B0
    R[bc+cc]=r
    R[bc+cc+'iB']=r@invB
    R[bc+cc+'iBiA']=r@invB@invA
P0=C0@B0;GP=P0.T@P0
for dc,Dback in [('D0',D0),('Dm',(D+D0)/2),('D',D)]:
    r=B0.T@C0.T@Dback.T@dD@P0
    R[dc]=r
    R[dc+'iP']=r@np.linalg.inv(GP)
for n in R:R[n]/=np.linalg.norm(R[n])/np.sqrt(12)
RF={n:np.einsum('ij,jck->ick',r,F0) for n,r in R.items()}
for n in ['identity','Tfull','M']:RF[n]=ES[n]
sets=[['identity','Tfull',n] for n in R]+[
 ['identity','Tfull','M','B0C0','B0C0iB'],
 ['identity','Tfull','M','B0C0','B0Cm','BmC0'],
 ['identity','Tfull','M','B0C0','D0'],
 ['identity','Tfull','M']+list(R)]
records=[];preds=[]
for si,names in enumerate(sets):
 for ridge in [.001,.01,.1,1]:
  P=np.zeros_like(F)
  for j in g:
   gg=g[g!=j]
   for band in [[0],list(range(1,8)),list(range(8,48))]:
    for c in range(2):
     X=np.stack([RF[n][gg][:,c,band].ravel() for n in names],1)
     xt=np.stack([RF[n][j,c,band] for n in names],1)
     y=F[gg][:,c,band].ravel()
     scale=np.sqrt(np.mean(X**2,axis=0)+1e-8);X/=scale;xt/=scale
     co=np.linalg.solve(X.T@X+ridge*len(y)*np.eye(len(names)),X.T@y)
     P[j,c,band]=xt@co
  e=P[g]-F[g]
  records.append((np.mean(np.sum(e[:,:,1:]**2,axis=(1,2))),np.mean(e[:,:,0]**2),si,ridge))
  preds.append(P)
print('best temporal reconstruction from deeper changes')
for ix in np.argsort(np.array(records)[:,0])[:20]:print(records[ix],sets[records[ix][2]])
print('best DC from deeper changes')
for ix in np.argsort(np.array(records)[:,1])[:8]:print(records[ix],sets[records[ix][2]])
np.savez('/work/deep_change_features.npz',F=F,F0=F0,**RF)
np.save('/work/deep_change_sets.npy',np.array(sets,dtype=object),allow_pickle=True)
np.save('/work/deep_change_records.npy',np.array(records))
np.save('/work/deep_change_predictions.npy',np.array(preds))
