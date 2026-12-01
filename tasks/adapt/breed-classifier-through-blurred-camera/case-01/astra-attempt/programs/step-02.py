# WHY: Analyze camera/filter coefficients only; no images, network outputs, or activations are computed.
import numpy as np
from scipy.linalg import orth
z=np.load("/work/source_weights.npz")
b=z["cam_blur"]; t=np.arange(-5,6)
print("blur variance", (b*t*t).sum(), "sigma", np.sqrt((b*t*t).sum()))
w=np.linspace(0,np.pi,17)
print("frequency/pi, blur response:")
for f,h in zip(w/np.pi, np.cos(np.outer(w,t))@b): print(round(float(f),4),round(float(h),6))
k=z["conv1_w"]
for i in range(32):
    a=k[i]
    dc=a.sum((1,2))
    eveny=(a+a[:,::-1,:])/2; oddy=a-eveny
    evenx=(a+a[:,:,::-1])/2; oddx=a-evenx
    print(i, "norm %.3f"%np.linalg.norm(a), "DC",np.round(dc,3),
          "odd-y %.2f"%(np.linalg.norm(oddy)/np.linalg.norm(a)),
          "odd-x %.2f"%(np.linalg.norm(oddx)/np.linalg.norm(a)),
          "bias %.3f"%z["conv1_b"][i])
