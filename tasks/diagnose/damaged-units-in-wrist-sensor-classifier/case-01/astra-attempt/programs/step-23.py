# WHY: Derive and validate low-frequency and bias-update predictors from weight-update products across layers.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
B=z['W2'];B0=ini['W2'];V3=z['W3'];V30=ini['W3'];V4=z['W4'];V40=ini['W4']
dB=B-B0;d3=V3-V30;d4=V4-V40
features={}
for frac in [0,.5,1]:
 bb=B0+frac*dB
 for f3 in [0,.5,1]:
  v3=V30+f3*d3
  features[f'bias3/{frac}/{f3}']=bb.T@v3.T@(z['b3']-ini['b3'])
  for f4 in [0,1]:
   v4=V40+f4*d4
   features[f'bias4/{frac}/{f3}/{f4}']=bb.T@v3.T@v4.T@(z['b4']-ini['b4'])
 features[f'bias2/{frac}']=bb.T@(z['b2']-ini['b2'])
brecs=[]
for name,x in features.items():
 X=np.c_[np.ones(12),x]
 for prior in [0,.5,1]:
  target=z['b1']-prior*ini['b1']
  P=[]
  for j in good:
   tr=good[good!=j];coef=np.linalg.lstsq(X[tr],target[tr],rcond=None)[0]
   P.append(prior*ini['b1'][j]+X[j]@coef)
  coef=np.linalg.lstsq(X[good],target[good],rcond=None)[0]
  pb=prior*ini['b1'][bad]+X[bad]@coef
  mse=np.mean((np.array(P)-z['b1'][good])**2)
  brecs.append((mse,name,prior,pb,np.array(P)))
print('Best deeper-layer bias update predictors')
for r in sorted(brecs,key=lambda r:r[0])[:12]:print(r[:4])
# Deconvolve low-frequency weight updates through the known initialization.
grecs=[];gfeatures={}
for modes in [1,2,3,4,5]:
 X0=C0[:,:,:modes].reshape(12,-1)
 for pre in [0,.5,1]:
  bb=B0+pre*dB;v3=V30+pre*d3;v4=V40+pre*d4
  matrices={
   'layer2':bb.T@dB@np.linalg.pinv(X0.T),
   'layer3':bb.T@v3.T@d3@np.linalg.pinv((B0@X0).T),
   'layer4':bb.T@v3.T@v4.T@d4@np.linalg.pinv((V30@B0@X0).T),
  }
  for name,P in matrices.items():
   P=P.reshape(12,2,modes)
   gfeatures[f'{name}/{modes}/{pre}']=P
   target=C[:,:,:modes]-C0[:,:,:modes]
   corr=np.corrcoef(P[good].ravel(),target[good].ravel())[0,1]
   # Per-channel DC least squares, predicting actual stored coefficients.
   X=np.c_[np.ones(12),P[:,:,0]]
   pred=[] 
   for j in good:
    tr=good[good!=j]
    coef=np.linalg.lstsq(X[tr],Y[tr,:2],rcond=None)[0]
    pred.append(X[j]@coef)
   pred=np.array(pred)
   coef=np.linalg.lstsq(X[good],Y[good,:2],rcond=None)[0]
   pb=X[bad]@coef
   mse=np.mean((pred-Y[good,:2])**2,axis=0)
   grecs.append(((name,modes,pre),corr,mse,pb,pred))
print('Best deconvolved DC predictors')
for out in [0,1]:
 for r in sorted(grecs,key=lambda r:r[2][out])[:8]:
  print('output',out,r[0],'corr',r[1],'RMSE',r[2][out]**.5,'prediction',r[3][:,out])
np.savez('/work/gradient_features.npz',**gfeatures)
np.savez('/work/gradient_bias_features.npz',**features)
np.savez('/work/gradient_dc_cv.npz',names=np.array([str(r[0]) for r in grecs]),
         mse=np.array([r[2] for r in grecs]),pred=np.array([r[3] for r in grecs]),loo=np.array([r[4] for r in grecs]))
