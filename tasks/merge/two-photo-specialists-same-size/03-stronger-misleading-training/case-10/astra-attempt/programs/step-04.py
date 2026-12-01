# WHY: Create fixed diagnostic inputs for EXECUTE; this code does not evaluate a network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(1909)
images=[]
images.append(np.zeros((3,64,64)))
for sigma in [0.5,2.0,6.0]:
    a=gaussian_filter(rng.normal(size=(3,64,64)), sigma=(0,sigma,sigma))
    a=a/(np.std(a)+1e-12)*0.8
    a+=rng.uniform(-0.5,0.5,size=(3,1,1))
    images.append(np.clip(a,-2,2))
np.save("/work/diagnostic.npy",np.asarray(images,dtype=np.float64))
print("Saved",np.asarray(images).shape)
