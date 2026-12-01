# WHY: Form fully signed composite weight kernels and compare their low-frequency color and spatial structure.
import numpy as np, sys
from scipy.ndimage import gaussian_filter
sys.path.insert(0,"/work")
from kernel_tools import composites
out={}
for p in [0.,.5,1.]:
    out[str(p)]=composites(W,variant="signed",normpower=p)
np.savez("/work/signed_kernels.npz",**out)
z=out["0.5"]
chars=" .:-=+*#%@"
for i in range(12):
    q=gaussian_filter(z[i],sigma=(0,3,3))
    a=q.mean(axis=0).reshape(16,4,16,4).mean(axis=(1,3))
    a=(a-np.quantile(a,.02))/(np.quantile(a,.98)-np.quantile(a,.02))
    print("\nUNIT",i)
    for row in np.clip(a,0,1):
        print("".join(chars[min(9,int(v*10))] for v in row))
    sums=q.sum(axis=(1,2))
    print("RGB direction",np.round(sums/np.linalg.norm(sums),3))
