# WHY: Create data-free diagnostic images for permitted EXECUTE calls; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(1631)
xs=[]
xs.append(np.zeros((3,64,64),dtype=np.float64))
xs.append(np.full((3,64,64),-2.,dtype=np.float64))
xs.append(np.full((3,64,64),2.,dtype=np.float64))
z=rng.normal(size=(3,64,64))
xs.append(np.clip(z, -2, 2))
for sig in [1.5,4,10,20]:
    z=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sig,sig))
    z=z/(np.std(z)+1e-12)*0.8
    xs.append(np.clip(z,-2,2))
np.save('/work/probes.npy',np.stack(xs))
# Save sources for convenient weight-only computations in later processes.
np.savez('/work/sources.npz',**W)
print('Saved eight synthetic probes and source weights.')
