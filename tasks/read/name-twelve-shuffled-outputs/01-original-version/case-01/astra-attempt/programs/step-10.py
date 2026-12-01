# WHY: Compute regularized dual weight dictionaries and their composite kernels, using only weight Gram matrices.
import numpy as np, sys
from scipy.ndimage import gaussian_filter
sys.path.insert(0,"/work")
from kernel_tools import composites
out={}
for lam in [.1,1.,10.]:
    D={k:np.array(v,copy=True) for k,v in W.items()}
    for key in ["fc1_w"]+[f"conv{i}_w" for i in range(1,7)]:
        a=W[key]; groups=4 if key=="conv4_w" else 1
        d=np.empty_like(a)
        for aa,dd in zip(np.split(a,groups),np.split(d,groups)):
            m=aa.reshape(len(aa),-1)
            gram=m@m.T
            dd[:]=np.linalg.solve(gram+lam*np.trace(gram)/len(gram)*np.eye(len(gram)),m).reshape(aa.shape)
        D[key]=d
    out[str(lam)]=composites(D)
np.savez("/work/dual_kernels.npz",**out)
chars=" .:-=+*#%@"
z=out["1.0"]
for i in range(12):
    q=gaussian_filter(z[i],sigma=(0,2,2))
    a=q.mean(axis=0).reshape(16,4,16,4).mean(axis=(1,3))
    a=(a-np.quantile(a,.02))/(np.quantile(a,.98)-np.quantile(a,.02))
    print("\nUNIT",i)
    for row in np.clip(a,0,1):
        print("".join(chars[min(9,int(v*10))] for v in row))
    sums=z[i].sum(axis=(1,2))
    print("RGB direction",np.round(sums/(np.linalg.norm(sums)+1e-12),3))
