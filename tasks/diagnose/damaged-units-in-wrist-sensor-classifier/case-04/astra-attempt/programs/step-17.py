# WHY: Evaluate parameter-only, shared spectral reconstruction models derived from initialization and cross-layer products.
import numpy as np
from scipy.fft import dct
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
g=np.array([0,1,3,4,5,7,8,9,11])
A=S['W1'];A0=I['W1'];B=S['W2'];B0=I['W2'];dB=B-B0
F=dct(A.reshape(12,2,48),norm='ortho',axis=2)
F0=dct(A0.reshape(12,2,48),norm='ortho',axis=2)
D=S['W4']-I['W4'];D-=D.mean(0);T=D@S['W3']@B
R={
 'identity':np.eye(12),
 'Tgram':T.T@T,
 'B0dB':B0.T@dB,
 'dBB0':dB.T@B0,
 'dBgram':dB.T@dB,
 'Bgram':B.T@B,
 'CBgram':(S['W3']@B).T@(S['W3']@B),
}
for k in R:
    R[k]=R[k]/(np.linalg.norm(R[k])/np.sqrt(12))
RF={k:np.einsum('ij,jck->ick',v,F0) for k,v in R.items()}
sets=[['identity'],['identity','Tgram'],['identity','B0dB'],['identity','dBB0'],
      ['identity','dBgram'],['identity','Bgram'],['identity','CBgram'],
      ['identity','Tgram','B0dB'],['identity','Tgram','dBB0'],
      ['identity','B0dB','dBB0'],list(R)]
bandslist=[
 [[0],list(range(1,8)),list(range(8,48))],
 [[0],list(range(1,4)),list(range(4,8)),list(range(8,16)),list(range(16,48))],
]
records=[];preds=[]
for si,names in enumerate(sets):
    for bi,bands in enumerate(bandslist):
        for cross in [False,True]:
            for ridge in [.001,.01,.1,1,10]:
                P=np.zeros_like(F)
                for j in g:
                    gg=g[g!=j]
                    for band in bands:
                        for c in range(2):
                            channels=[0,1] if cross else [c]
                            X=np.stack([RF[n][gg][:,cc,band].ravel() for n in names for cc in channels],1)
                            xt=np.stack([RF[n][j,cc,band] for n in names for cc in channels],1)
                            y=F[gg][:,c,band].ravel()
                            scale=np.sqrt(np.mean(X**2,axis=0)+1e-8)
                            X=X/scale;xt=xt/scale
                            coef=np.linalg.solve(X.T@X+ridge*len(y)*np.eye(X.shape[1]),X.T@y)
                            P[j,c,band]=xt@coef
                e=P[g]-F[g]
                records.append((np.mean(np.sum(e**2,axis=(1,2))),np.mean(e[:,:,0]**2),
                                np.mean(np.sum(e[:,:,1:]**2,axis=(1,2))),si,bi,cross,ridge))
                preds.append(P)
print('best full spectra')
for k in np.argsort([r[0] for r in records])[:15]:print(records[k],sets[records[k][3]])
print('best non-DC spectra')
for k in np.argsort([r[2] for r in records])[:15]:print(records[k],sets[records[k][3]])
print('best DC')
for k in np.argsort([r[1] for r in records])[:15]:print(records[k],sets[records[k][3]])
np.save('/work/spectral_results.npy',np.array(records))
np.save('/work/spectral_predictions.npy',np.array(preds))
np.savez('/work/spectral_features.npz',F=F,F0=F0,T=T,**RF)
