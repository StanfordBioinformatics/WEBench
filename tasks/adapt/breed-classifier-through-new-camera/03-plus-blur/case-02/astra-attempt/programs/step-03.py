# WHY: Analyze only weight tensors and the camera's linear transfer function; no network is evaluated.
import numpy as np
from scipy.linalg import svd
d = np.load("/work/source_arrays.npz")
k = d["conv1_w"]
h = d["cam_blur"]
off = np.arange(-5,6)
print("blur variance per axis:", np.sum(h*off**2))
print("colour inverse:\n", np.linalg.inv(float(d["cam_gain"][0])*d["cam_mix"]))
print("gamma input u bounds:")
r = float(d["cam_gain"][0])*d["cam_mix"].sum(1)
print(np.stack([.5-.5*r,.5+.5*r],axis=1))
print("spatial DC, norm, odd-height fraction, odd-width fraction by filter:")
for j in range(32):
    z=k[j]
    print(j, np.round(z.sum((1,2)),3), round(float(np.linalg.norm(z)),3),
          round(float(np.linalg.norm((z-z[:,::-1,:])/2)/np.linalg.norm(z)),3),
          round(float(np.linalg.norm((z-z[:,:,::-1])/2)/np.linalg.norm(z)),3))
print("channel/spatial SVD singular values:", svd(k.reshape(32,-1),compute_uv=False))
for f in [0,.125,.25,.375,.5,.625,.75,.875,1.]:
    print("frequency/pi",f,"blur transfer",np.sum(h*np.cos(np.pi*f*off)))
print("first-layer average spatial autocorrelation:")
for dy,dx in [(0,1),(0,2),(1,0),(2,0),(1,1)]:
    a=k[:,:,:3-dy,:5-dx]
    b=k[:,:,dy:,dx:]
    print((dy,dx),float(np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b))))
