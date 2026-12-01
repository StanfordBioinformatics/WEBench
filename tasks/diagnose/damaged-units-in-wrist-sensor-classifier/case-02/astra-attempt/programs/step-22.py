# WHY: Reconstruct the verified initialization and compare training residuals across units; no network evaluations are performed.
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.fft import dct
z=np.load('/work/source.npz')
seed=int(np.load('/work/full_seed_scan.npz')['hits'][0])
r=np.random.RandomState(seed).randint(0,2**32,size=80564,dtype=np.uint32)
u=(r&0xffffff).astype(np.float64)/2**24
init={};off=0
for k,fan in [('W1',96),('b1',96),('W2',12),('b2',12),('W3',256),('b3',256),('W4',256),('b4',256)]:
    bound=float(np.float32(1/np.sqrt(fan))); n=z[k].size
    init[k]=(u[off:off+n]*(2*bound)-bound).astype(np.float32).astype(np.float64).reshape(z[k].shape)
    off+=n
print('exact W2 row169 match',np.array_equal(init['W2'][169],z['W2'][169]))
print('exact W3 column169 match',np.array_equal(init['W3'][:,169],z['W3'][:,169]))
for k in z.files:
    print(k,'init residual norm',np.linalg.norm(z[k]-init[k]),'exact equal fraction',np.mean(z[k]==init[k]))
A=z['W1']; A0=init['W1']; delta=A-A0
a=A.reshape(12,2,48); a0=A0.reshape(12,2,48)
hp=lambda t:(t-gaussian_filter1d(t,1.5,axis=-1)).reshape(12,96)
hh=hp(a);hh0=hp(a0); hd=hp(a-a0)
print('row: high-frequency initial correlation, residual high-frequency norm, residual norm, delta bias')
for j in range(12):
    print(j, np.dot(hh[j],hh0[j])/np.linalg.norm(hh[j])/np.linalg.norm(hh0[j]),
          np.linalg.norm(hd[j]),np.linalg.norm(delta[j]),z['b1'][j]-init['b1'][j])
print('delta W1 low DCTs')
print(np.round(dct(delta.reshape(12,2,48),norm='ortho',axis=-1)[:,:,:6],4))
np.savez('/work/initial.npz',**init)
np.savez('/work/deltas.npz',**{k:z[k]-init[k] for k in z.files})
