# WHY: Analyze only camera and convolution-weight operators; no images or network activations are computed.
import numpy as np
d = np.load("/work/source_weights.npz")
b = d["cam_blur"]
t = np.arange(-5, 6)
print("blur sigma:", np.sqrt(np.sum(b*t*t)))
freqs = np.array([0,.025,.05,.075,.10,.15,.20,.25,.30,.40,.50])
print("frequencies and 1D blur response:")
print(np.column_stack((freqs, np.cos(2*np.pi*freqs[:,None]*t)@b)))
k = d["conv1_w"]
print("conv1 per-output: norm, DC norm, vertical first-moment norm, horizontal first-moment norm")
yy = np.arange(-1,2)
xx = np.arange(-2,3)
for i in range(32):
    print(i, np.round([
        np.linalg.norm(k[i]),
        np.linalg.norm(k[i].sum((-1,-2))),
        np.linalg.norm(np.einsum("cyx,y->c",k[i],yy)),
        np.linalg.norm(np.einsum("cyx,x->c",k[i],xx))
    ],4), "bias",round(float(d["conv1_b"][i]),4))
print("Aggregate spatial profiles (squared energy):")
print(np.round(np.sum(k*k,axis=(0,1)),5))
print("Representative spatial kernels summed over color:")
for i in [0,1,2,3,4,5,6,7]:
    print(i,np.round(k[i].sum(0),3))
