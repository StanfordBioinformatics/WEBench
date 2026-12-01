# WHY: Project saved spatial weight-coefficient maps onto the RGB DC subspace
# of conv1, using regularized least squares between weight-derived tensors.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=180)
p=np.load("/work/spatial_paths.npz")
A=W["conv1_w"].sum((2,3))
U,s,Vh=np.linalg.svd(A,full_matrices=False)
inv=(U*(s/(s*s+.1*s[0]**2)))@Vh
print("RGB DC singular values",s)
for mode in ["linear","contrast","contrast_gate"]:
    d=p[mode+"_conv1_coeff"]
    rgb=np.einsum("nchw,ck->nkhw",d,inv,optimize=True)
    rgb=np.stack([gaussian_filter(q,sigma=(0,1,1)) for q in rgb])
    print("\n",mode,"total RGB projection\n",rgb.mean((2,3)))
    print("region luminance: top center, middle center, bottom center, sides")
    lum=rgb.mean(1)
    reg=np.stack([lum[:,3:11,8:24].mean((1,2)),lum[:,11:21,8:24].mean((1,2)),
                  lum[:,21:29,8:24].mean((1,2)),
                  (lum[:,:,:5].mean((1,2))+lum[:,:,-5:].mean((1,2)))/2],1)
    print(reg*1000)
    if mode=="contrast":
        # Signed coefficient maps, with one common scale per unit.
        for u in [0,1,3,7,9,10,11]:
            q=lum[u].reshape(16,2,16,2).mean((1,3))
            print("unit",u,"RGB-DC luminance projection")
            q=(q-q.min())/(np.ptp(q)+1e-12)
            for r in q: print("".join(" .:-=+*#%@"[min(9,int(v*10))] for v in r))
np.savez("/work/dc_projection.npz",inverse=inv)
