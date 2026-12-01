# WHY: Make unlabelled multiscale texture probes for EXECUTE; no network computation here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(5371)
def field():
    z=rng.normal(size=(64,64))
    for sigma in (.8,2,4,8):
        v=gaussian_filter(rng.normal(size=z.shape), sigma, mode='reflect')
        z+=rng.uniform(.6,1.8)*(v-v.mean())/(v.std()+1e-8)
    return (z-z.mean())/z.std()
X=[]
for _ in range(16):
    gray=field()
    x=rng.uniform(.7,1.3)*gray[None]+rng.uniform(.1,.45)*np.array([field() for i in range(3)])+rng.uniform(-.4,.4,size=(3,1,1))
    X.append(x.clip(-2,2))
np.save('/work/scale_probe.npy',np.array(X).reshape(16,-1))
