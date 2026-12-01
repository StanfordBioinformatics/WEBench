# WHY: Finalize the weight-only candidate, verify its arrays, and generate unlabeled synthetic inputs solely for a post-design sanity check.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path
candidate=dict(np.load('/work/tensor_robust_best.npz'))
expected={'conv6_w':(28,128,7,1),'conv6_b':(28,),
          'fc1_w':(128,28),'fc1_b':(128,)}
assert set(candidate)==set(expected)
for name,shape in expected.items():
    a=candidate[name]
    assert a.shape==shape and a.dtype==np.float64
    assert np.isfinite(a).all() and np.abs(a).max()<=1e6
    print(name,a.shape,a.dtype,'max_abs',float(np.abs(a).max()))
np.savez('/work/answer.npz',**candidate)
rng=np.random.default_rng(202607)
images=[]
for i in range(8):
    img=np.zeros((3,64,64),dtype=np.float64)
    for sigma,amp in [(1.,.15),(3.,.35),(9.,.65),(20.,.5)]:
        noise=rng.normal(size=(3,64,64))
        texture=gaussian_filter(noise,sigma=(0,sigma,sigma),mode='reflect')
        texture/=np.std(texture,axis=(1,2),keepdims=True)+1e-12
        img+=amp*texture
    shared=gaussian_filter(rng.normal(size=(64,64)),sigma=5,mode='reflect')
    shared/=shared.std()
    img=.55*img+.5*shared[None,:,:]+rng.uniform(-.4,.4,size=(3,1,1))
    images.append(2*np.tanh(img/1.6))
images=np.asarray(images,dtype=np.float32)
np.save('/work/sanity_inputs.npy',images)
Path('/work/design_notes.txt').write_text(
    'Final candidate: RobustTensorCompression, 28 channels, degree 12.\n'
    'Metrics: raw 0.25, layer-5 products rho=0 0.25, rho=0.6 0.50.\n'
    'Weight-only tensor residual 12.478143404045056 / target = 0.04369702745450407.\n'
    'All optimization preceded synthetic EXECUTE checks; no behavioral fitting.\n'
    'Natural-photograph accuracy is unmeasured.\n')
print('Saved final answer and synthetic sanity inputs.',images.shape)
