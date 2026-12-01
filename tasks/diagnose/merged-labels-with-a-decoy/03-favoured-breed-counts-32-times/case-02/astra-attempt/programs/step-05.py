# WHY: Build a fixed, non-adaptive set of synthetic probes for EXECUTE; this does not run a network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(64012)
samples=[]; descriptions=[]
for level in [-1.8,-1.,0.,1.,1.8]:
    samples.append(np.full((3,64,64),level,dtype=np.float64))
    descriptions.append("constant "+str(level))
for scale in [1.,4.,12.]:
    t=gaussian_filter(rng.standard_normal((64,64)),scale)
    t=(t-t.mean())/t.std()
    for level in [-1.2,0.,1.2]:
        samples.append(np.repeat(np.clip(level+0.6*t,-2,2)[None],3,axis=0))
        descriptions.append(f"gray texture mean={level} scale={scale}")
for col in [[.4,-.4,-1.2],[1.1,.8,.5]]:
    t=gaussian_filter(rng.standard_normal((64,64)),3.)
    t=(t-t.mean())/t.std()
    samples.append(np.clip(np.array(col)[:,None,None]+.4*t[None],-2,2))
    descriptions.append("warm texture "+str(col))
np.save("/work/probes.npy",np.stack(samples))
print(list(enumerate(descriptions)))
