# WHY: Display smoothed effective weight kernels and their spatial moments; these remain filter summaries, not network responses.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
D=np.load("/work/spatial_filters.npz")
p=D["contrast_guided"]
chars=" .:-=+*#%@"
for u in range(12):
    a=gaussian_filter(p[u],sigma=(0,3,3))
    H,V=a.shape[1:]
    # Central receptive-field window.
    a=a[:,15:80,14:79]
    planes=[a.sum(axis=0),a[0]-a[2],a[0]+a[2]-2*a[1]]
    images=[]
    for z in planes:
        z=zoom(z,(17/z.shape[0],17/z.shape[1]),order=1)
        scale=max(np.max(abs(z)),1e-12)
        idx=np.clip(np.rint((z/scale+1)*4.5).astype(int),0,9)
        images.append(["".join(chars[v] for v in row) for row in idx])
    print("\nUNIT",u,"   luminance           red-minus-blue      magenta-minus-green")
    for rows in zip(*images):print("  ".join(rows))
    scale=np.sqrt(np.mean(a*a))
    print("RGB top/middle/bottom:",np.round(np.stack([a[:,:22].mean((1,2)),a[:,22:43].mean((1,2)),a[:,43:].mean((1,2))])/scale,2))
