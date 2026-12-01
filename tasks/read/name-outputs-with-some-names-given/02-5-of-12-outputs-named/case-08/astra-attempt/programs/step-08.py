# WHY: Inspect spatial luminance and colour contrasts of already-computed compound weight filters, using named units for interpretation.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
np.set_printoptions(precision=2,suppress=True,linewidth=150)
Z=np.load("/work/spatial_weight_filters.npz")
for mode in ["signed","positive_direction","group_contrast"]:
    D=Z[mode+"_filters"]
    L=gaussian_filter(D.mean(axis=1),sigma=(0,6,6))
    h,w=L.shape[1:]
    yy,xx=np.mgrid[:h,:w]
    r=np.sqrt(((yy-(h-1)/2)/h)**2+((xx-(w-1)/2)/w)**2)
    center=r<0.16; ring=(r>0.22)&(r<0.38)
    scale=np.sqrt(np.mean(L*L,axis=(1,2)))
    c=L[:,center].mean(axis=1)/scale
    b=L[:,ring].mean(axis=1)/scale
    print(mode,"central, surrounding, difference (normalized filter coefficients)")
    print(np.column_stack([c,b,c-b]))
    if mode in ["positive_direction","group_contrast"]:
        for u in [0,3,4,9,11]:
            T=zoom(L[u],(9/h,9/w),order=1)
            T/=max(abs(T).max(),1e-12)
            print(mode,"unit",u,"\n",np.round(T,1))
