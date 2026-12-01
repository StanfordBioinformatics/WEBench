# WHY: Analyze filters and camera frequency response only; no network is evaluated.
import numpy as np
from scipy.linalg import svd
z = np.load("/work/source_weights.npz")
k = z["conv1_w"]
b = z["cam_blur"]
freq = np.array([0,.05,.1,.15,.2,.25,.3,.4,.5])
resp = np.cos(2*np.pi*freq[:,None]*np.arange(-5,6)) @ b
print("cycles/pixel, one-axis blur response:")
print(np.c_[freq,resp])
print("First-layer spatial/color singular values:",
      svd(k.reshape(32,-1),compute_uv=False))
print("Per-filter spatial statistics: norm, DC norm, vertical odd norm, horizontal odd norm")
for i,w in enumerate(k):
    print(i, np.round([np.linalg.norm(w),np.linalg.norm(w.sum((1,2))),
                     np.linalg.norm((w-w[:,::-1,:])/2),
                     np.linalg.norm((w-w[:,:,::-1])/2)],4))
print("Mean spatial energy:\n",np.round(np.sum(k*k,(0,1)),4))
print("First-layer biases:\n",z["conv1_b"])
print("First 8 filters, RGB sum:\n",np.round(k[:8].sum(1),3))
