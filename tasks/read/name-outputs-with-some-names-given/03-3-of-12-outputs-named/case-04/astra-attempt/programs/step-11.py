# WHY: Compare spatial weight-template relationships at several depths and frequency scales.
import numpy as np
from scipy.ndimage import gaussian_filter
w=np.load("/work/weights.npz")
z=np.load("/work/spatial_templates.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for key in ["positive_layer6","positive_layer5","positive_layer4","positive_layer3","positive_layer2"]:
    f=z[key].astype(float)
    print("\n",key)
    for mode in ["full","spatial_mean","smooth","detail"]:
        if mode=="spatial_mean":d=f.mean((2,3))
        elif mode in ["smooth","detail"]:
            sm=gaussian_filter(f,(0,0,1,1))
            d=sm if mode=="smooth" else f-sm
        else:d=f
        d=d.reshape(12,-1);d-=d.mean(0)
        d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-10
        c=d@d.T
        print(mode, "all-unit similarities to 2,10,11\n",c[:,[2,10,11]])
        if mode=="full":print("full matrix\n",c)
