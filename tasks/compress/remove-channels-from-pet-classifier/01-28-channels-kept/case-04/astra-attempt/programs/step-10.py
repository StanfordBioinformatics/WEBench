# WHY: Freeze and validate the chosen arrays, then prepare synthetic inputs for a non-fitting sanity check.
import numpy as np, hashlib, json
from scipy.ndimage import gaussian_filter
path='/work/answer.npz'
a=np.load(path)
shapes={'conv6_w':(28,128,7,1),'conv6_b':(28,),'fc1_w':(128,28),'fc1_b':(128,)}
assert set(a.files)==set(shapes)
for k,shape in shapes.items():
    z=a[k]
    assert z.shape==shape and z.dtype==np.float64
    assert np.isfinite(z).all() and np.max(np.abs(z))<=1e6
    print(k,shape,'maximum absolute entry',float(np.max(np.abs(z))))
digest=hashlib.sha256(open(path,'rb').read()).hexdigest()
open('/work/frozen_sha256.txt','w').write(digest)
print('frozen SHA256',digest)
rng=np.random.default_rng(82317)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images=[]
images.append(np.zeros((3,64,64)))
images.append(np.array([xx,yy,.5*(xx+yy)]))
images.append(np.stack([np.sin(10*xx)*np.cos(8*yy),
                        np.sin(6*xx+3*yy),np.cos(7*yy)]))
images.append(rng.uniform(-1.5,1.5,size=(3,64,64)))
for scale in [1.0,2.0,4.0,8.0]:
    z=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,scale,scale))
    z=z/(z.std(axis=(1,2),keepdims=True)+1e-12)
    z=.65*z+rng.uniform(-.6,.6,size=(3,1,1))
    images.append(np.clip(z,-2,2))
inputs=np.asarray(images,dtype=np.float32)
np.save('/work/sanity_inputs.npy',inputs)
print('sanity input shape',inputs.shape,'range',float(inputs.min()),float(inputs.max()))
d=np.load('/work/final_decomposition.npz')
print('final algebraic residuals',
      {k:float(d[k]) for k in ['value','point_residual','pooled_residual']})
