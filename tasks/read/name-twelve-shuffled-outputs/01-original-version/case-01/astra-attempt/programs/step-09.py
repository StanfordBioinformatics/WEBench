# WHY: Summarize spatial and color differences among previously computed weight kernels; no network is evaluated.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/composite_kernels.npz")["p0.5"]
z=z/np.linalg.norm(z.reshape(12,-1),axis=1)[:,None,None,None]
smooth=gaussian_filter(z,sigma=(0,0,2.5,2.5))
contrast=smooth-smooth.mean(axis=0,keepdims=True)
chars=" .:-=+*#%@"
for i in range(12):
    print("\nUNIT",i,"smoothed luminance | contrast luminance")
    aa=[]
    for q in [smooth[i],contrast[i]]:
        a=q.mean(axis=0).reshape(16,4,16,4).mean(axis=(1,3))
        a=(a-np.quantile(a,.02))/(np.quantile(a,.98)-np.quantile(a,.02))
        aa.append(np.clip(a,0,1))
    for r in range(16):
        print("".join(chars[min(9,int(v*10))] for v in aa[0][r])+" | "+
              "".join(chars[min(9,int(v*10))] for v in aa[1][r]))
    print("contrast RGB sums",np.round(contrast[i].sum(axis=(1,2)),3))
    print("central RGB sums",np.round(contrast[i,:,16:48,16:48].sum(axis=(1,2)),3))
