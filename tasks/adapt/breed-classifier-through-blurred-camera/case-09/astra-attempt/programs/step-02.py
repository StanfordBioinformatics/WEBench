# WHY: Analyze spatial moments, channel structure, and camera spectrum using weights only.
import numpy as np
W = np.load("/work/source_arrays.npz")
b = W["cam_blur"]
t = np.arange(-5,6)
print("blur sum, variance, sigma:", b.sum(), b @ (t*t), np.sqrt(b @ (t*t)))
freq=np.array([0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1])*np.pi
print("frequency/pi and transfer:", np.c_[freq/np.pi,np.cos(freq[:,None]*t) @ b])
k=W["conv1_w"]
yy,xx=np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
print("channel: norm, bias, RGB sums, vertical/horizontal luminance moments")
for i in range(32):
    print(i, np.round([np.linalg.norm(k[i]), W["conv1_b"][i], *k[i].sum((1,2)), 
        (k[i]*yy).sum(),(k[i]*xx).sum()],4))
flat=k.reshape(32,-1)
cos = flat@flat.T / np.outer(np.linalg.norm(flat,axis=1),np.linalg.norm(flat,axis=1))
np.fill_diagonal(cos,0)
print("most opposed filter pairs:", sorted([(float(cos[i,j]),i,j) for i in range(32) for j in range(i)])[:12])
print("conv1 spatial weight energy", np.round((k*k).sum((0,1)),3))
