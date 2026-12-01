# WHY: Test cross-layer update reciprocity using only initial and trained weight/bias tensors.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz');ini=np.load('/work/init.npz')
good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
B=z['W2'];B0=ini['W2'];D=B-B0;db=z['b2']-ini['b2']
y=z['b1']-ini['b1']
np.set_printoptions(precision=5,suppress=True,linewidth=200)
print('Bias-update predictors and correlations')
features={}
for name,M in [('initial',B0),('final',B),('average',(B+B0)/2),('delta',D)]:
    for vn,v in [('db2',db),('b2',z['b2'])]:
        p=M.T@v
        features[name+'/'+vn]=p
        scale=p[good]@y[good]/(p[good]@p[good])
        print(name,vn,'corr',np.corrcoef(p[good],y[good])[0,1],
              'gain',scale,'bias repair',ini['b1'][bad]+scale*p[bad])
# Direct low-frequency update deconvolution from W2 changes.
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
C0=dct(ini['W1'].reshape(12,2,48),axis=-1,norm='ortho')
for modes in [1,2,3,4,5]:
    X=C0[:,:,:modes].reshape(12,-1)
    for name,M in [('initial',B0),('final',B),('average',(B+B0)/2)]:
        G=M.T@D
        P=G@np.linalg.pinv(X.T)
        Y=(C[:,:,:modes]-C0[:,:,:modes]).reshape(12,-1)
        coef=np.sum(P[good]*Y[good])/np.sum(P[good]**2)
        corr=np.corrcoef(P[good].ravel(),Y[good].ravel())[0,1]
        print('Update deconvolution',modes,name,'gain',coef,'corr',corr)
np.savez('/work/update_bias_features.npz',**features)
