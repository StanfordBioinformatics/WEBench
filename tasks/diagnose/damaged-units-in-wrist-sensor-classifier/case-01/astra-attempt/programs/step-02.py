# WHY: Look for initialization fingerprints and smooth temporal structure using only the stored tensors.
import numpy as np, importlib.util
z=np.load('/work/source.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=200)
for name,lim in [('W2',1/np.sqrt(12)),('W3',1/16),('W4',1/16)]:
    a=z[name]
    bounded=np.flatnonzero(np.max(np.abs(a),axis=1)<=lim)
    print(name,'rows entirely in initialization range:',bounded)
    print('row maxabs quantiles',np.quantile(np.max(np.abs(a),axis=1),[0,.05,.1,.25,.5,.75,1]))
    for j in bounded[:5]: print(j,a[j,:12])
print('torch installed:',importlib.util.find_spec('torch') is not None)
from scipy.fft import dct
a=z['W1']
for j in range(12):
    c=dct(a[j].reshape(2,48),norm='ortho')
    print('row',j,'bias',z['b1'][j],'DCT first 8 HR/steps',c[:,:8],
          'high frequency norm',np.linalg.norm(c[:,12:]))
print('W2 means',z['W2'].mean(axis=0))
print('W2 bias projections',z['W2'].T@z['b2'])
