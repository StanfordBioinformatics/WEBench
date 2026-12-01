# WHY: Construct a predetermined, unlabelled probe set for EXECUTE; this code does not run the network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(74182)
xs=[]; names=[]
for val in [-2,-1,0,1,2]:
    xs.append(np.full((3,64,64),val)); names.append('uniform_'+str(val))
for rgb in [[1,-1,-1],[-1,1,-1],[-1,-1,1],[.7,.1,-.5]]:
    xs.append(np.broadcast_to(np.array(rgb)[:,None,None],(3,64,64)).copy());names.append('colour_'+str(rgb))
for sigma in [0,1,2,4,8,12,20]:
    x=gaussian_filter(rng.standard_normal((3,64,64)),sigma=(0,sigma,sigma))
    x=x/(np.std(x)+1e-10)
    xs.append(np.clip(x,-2,2));names.append('noise_sigma_'+str(sigma))
np.save('/work/probes1.npy',np.stack(xs).astype(np.float32))
np.save('/work/probes1_names.npy',np.array(names))
print(names)
