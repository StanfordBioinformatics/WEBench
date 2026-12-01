# WHY: Display low-resolution summaries of transposed weight maps, preserving
# inhibitory connections in the earliest layers. No network is run.
import numpy as np
from scipy.ndimage import gaussian_filter
import sys
sys.path.insert(0,"/work")
from weight_maps import transpose_kernel
F=np.asarray(W["fc2_w"]); F-=F.mean(0) if F.flags.writeable else 0
# Avoid modifying any supplied array: use an explicit copy for centering.
F=np.array(W["fc2_w"],copy=True); F-=F.mean(0)
p=np.maximum(F@W["fc1_w"],0)
yy,xx=np.mgrid[:8,:8]
space=np.exp(-((yy-3.5)**2+(xx-3.5)**2)/2); space/=space.sum()
p=p[:,:,None,None]*space
records={}
for k,hw,st,pad,dil,grp in [
    (6,(8,8),(1,1),(3,0),(1,1),1),
    (5,(8,8),(1,1),(0,3),(1,1),1),
    (4,(8,8),(1,1),(1,1),(1,1),4),
    (3,(16,16),(1,1),(2,2),(2,2),1),
    (2,(32,32),(2,2),(2,1),(1,1),1)]:
    if k==3: p=np.repeat(np.repeat(p,2,2),2,3)/4
    r=transpose_kernel(p,np.asarray(W[f"conv{k}_w"]),hw,st,pad,dil,grp)
    if k==4: r+=p
    if k>=3: r=np.maximum(r,0)
    p=r
    records[f"p{k}"]=p
norm=np.linalg.norm(np.asarray(W["conv1_w"]).reshape(32,-1),axis=1)
maps={}
for power in [0,2]:
    r=transpose_kernel(p/norm[None,:,None,None]**power,
                       np.asarray(W["conv1_w"]),(64,64),(2,2),(1,2))
    maps[f"power{power}"]=r
np.savez("/work/early_signed_maps.npz",**maps,**records)
r=gaussian_filter(maps["power2"],sigma=(0,0,3,3))
lum=r.sum(1)/np.sqrt(3)
warm=(r[:,0]-r[:,2])/np.sqrt(2)
lum-=lum.mean(0)
warm-=warm.mean(0)
chars=np.array(list(" .:-=+*#%@"))
def text(a):
    a=a.reshape(16,4,16,4).mean((1,3))
    scale=max(np.max(np.abs(a)),1e-12)
    idx=np.clip(np.floor((a/scale+1)*4.99),0,9).astype(int)
    return ["".join(chars[row]) for row in idx]
print("Darker symbols = larger positive coefficient; '=' is near zero.")
for u in range(12):
    print("\nUNIT",u,"       LUMINANCE           WARMTH")
    for a,b in zip(text(lum[u]),text(warm[u])): print(a+"    "+b)
