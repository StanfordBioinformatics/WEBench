# WHY: Render previously computed weight motifs and inspect learned filter
# geometry. No inputs are supplied to the source network.
import numpy as np
from scipy.ndimage import gaussian_filter
D=np.load("/work/reverse_motifs.npz")
chars=" .:-=+*#%@"
def render(a, h=24, w=32):
    a=gaussian_filter(a,1)
    yy=np.linspace(0,a.shape[0]-1,h).astype(int)
    xx=np.linspace(0,a.shape[1]-1,w).astype(int)
    a=a[np.ix_(yy,xx)]
    lo,hi=np.quantile(a,[.02,.98])
    a=np.clip((a-lo)/(hi-lo+1e-12),0,1)
    return ["".join(chars[int(t*9)] for t in row) for row in a]
V=D["contrast_level1"]
V=V-V.mean(0,keepdims=True)
for start in range(0,12,3):
    blocks=[render(V[u].mean(0)) for u in range(start,start+3)]
    print("UNITS",start,start+1,start+2)
    print("\n".join("  ".join(lines) for lines in zip(*blocks)))
print("First-layer luminance kernels (scaled to integer peak 9):")
for c,K in enumerate(W["conv1_w"]):
    A=K.sum(0); A=np.rint(9*A/(abs(A).max()+1e-12)).astype(int)
    print(c, "b",round(W["conv1_b"][c],3),
          "RGB-DC",np.round(K.sum((1,2)),2).tolist(),"Y\n",A)
