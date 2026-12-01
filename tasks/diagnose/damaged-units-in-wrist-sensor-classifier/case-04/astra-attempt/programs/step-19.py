# WHY: Test shared temporal operators for reconstructing intact filter coefficients, with no network execution.
import numpy as np
from scipy.linalg import cho_factor,cho_solve
S=np.load('/work/source.npz');I=np.load('/work/init.npz');SF=np.load('/work/spectral_features.npz')
from scipy.fft import idct
good=np.array([0,1,3,4,5,7,8,9,11])
A=S['W1'].reshape(12,2,48); A0=I['W1'].reshape(12,2,48)
Y=A-A.mean(2,keepdims=True)
P0=A0-A0.mean(2,keepdims=True)
RF={n:idct(SF[n],norm='ortho',axis=2) for n in ['identity','Tgram','B0dB']}
def shift(v,lag,mode):
    if lag==0:return v
    p=abs(lag)
    z=np.pad(v,((0,0),(0,0),(p,p)),mode=mode)
    return z[:,:,p+lag:p+lag+48]
records=[];predictions=[];configs=[]
for mode in ['symmetric','wrap']:
  for width in [4,12,24]:
    for symmetric in [True,False]:
      names=['identity','Tgram','B0dB']
      lags=range(0,width+1) if symmetric else range(-width,width+1)
      for cross in [False,True]:
        designs=[]
        for c in range(2):
          channels=[0,1] if cross else [c]
          xx=[]
          for n in names:
            for cc in channels:
              for lag in lags:
                v=shift(RF[n],lag,mode)
                if symmetric and lag:
                    v=(v+shift(RF[n],-lag,mode))/2
                z=v[:,cc,:];z=z-z.mean(1,keepdims=True)
                xx.append(z)
          designs.append(np.stack(xx,axis=2))
        for ridge in [.01,.1,1,10]:
          pred=np.zeros_like(Y)
          for j in good:
            g=good[good!=j]
            for c in range(2):
              X=designs[c][g].reshape(-1,designs[c].shape[-1]);xt=designs[c][j]
              y=(Y[g,c]-P0[g,c]).ravel()
              scale=np.sqrt(np.mean(X**2,axis=0)+1e-8)
              X=X/scale;xt=xt/scale
              coef=cho_solve(cho_factor(X.T@X+ridge*len(y)*np.eye(X.shape[1])),X.T@y)
              pred[j,c]=P0[j,c]+xt@coef
          err=pred[good]-Y[good]
          score=np.mean(np.sum(err**2,axis=(1,2)))
          records.append(score);configs.append((mode,width,symmetric,cross,ridge));predictions.append(pred)
order=np.argsort(records)
for ix in order[:20]:print(records[ix],configs[ix])
np.save('/work/convolution_scores.npy',np.array(records))
np.save('/work/convolution_configs.npy',np.array(configs,dtype=object),allow_pickle=True)
np.save('/work/convolution_predictions.npy',np.array(predictions))
