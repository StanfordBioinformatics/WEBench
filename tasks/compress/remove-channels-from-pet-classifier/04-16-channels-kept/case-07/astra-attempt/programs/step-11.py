# WHY: Write the final standalone 16-channel candidate and verify its required numerical properties.
import numpy as np, glob
from scipy.special import ndtr
S=np.load('/work/source_arrays.npz')
paths=glob.glob('/work/spatial_factor_*.npz')
path=min(paths,key=lambda p:float(np.load(p)['loss']))
R=np.load(path)
alpha,t,V,mean=R['alpha'],R['t'],R['V'],R['mean']
std=np.sqrt(S['bn6_var'].astype(np.float64)+1e-5)
Q=S['conv6_w'].astype(np.float64).reshape(128,-1)/std[:,None]
qb=(S['conv6_b'].astype(np.float64)-S['bn6_mean'])/std
gamma=S['bn6_gamma'].astype(np.float64)
ts=S['bn6_beta'].astype(np.float64)/gamma
zero_coefficient=np.exp(-ts*ts/2)/np.sqrt(2*np.pi)+ts*ndtr(ts)
answer={
    'conv6_w':(alpha@Q).reshape(16,128,7,1).astype(np.float64),
    'conv6_b':(alpha@qb+t).astype(np.float64),
    'fc1_w':V.astype(np.float64),
    'fc1_b':(S['fc1_b'].astype(np.float64)+(S['fc1_w']*gamma[None,:])@zero_coefficient-V@mean).astype(np.float64)
}
expected={'conv6_w':(16,128,7,1),'conv6_b':(16,),'fc1_w':(128,16),'fc1_b':(128,)}
for name,a in answer.items():
    assert a.shape==expected[name] and a.dtype==np.float64
    assert np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e6
    print(name,a.shape,a.dtype,'maximum magnitude',np.max(np.abs(a)))
np.savez('/work/answer.npz',**answer)
print('selected weight factorisation',path)
print('weight-tensor objective residual',float(R['loss']))
print('EXECUTE passes used: 0')
