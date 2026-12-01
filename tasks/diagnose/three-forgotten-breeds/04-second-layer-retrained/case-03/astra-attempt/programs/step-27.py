# WHY: Build predetermined scale transformations of the shaded probes, with no output-based optimization.
import numpy as np
from scipy.ndimage import map_coordinates
x=np.load("/work/shaded.npy")
y,z=np.mgrid[0:64,0:64]
out=[]
for i,im in enumerate(x):
 scale=[1.35,1.55,1.75,1.45][(i//16)%4]
 yy=(y-31.5)/scale+31.5
 xx=(z-31.5)/scale+31.5
 a=np.stack([map_coordinates(c,[yy,xx],order=3,mode="nearest") for c in im])
 out.append(np.clip(a,-2,2))
a=np.asarray(out,dtype=np.float32)
np.save("/work/closeups.npy",a)
for k in range(8):np.save(f"/work/close_{k:02d}.npy",a[16*k:16*k+16])
print(a.shape)
