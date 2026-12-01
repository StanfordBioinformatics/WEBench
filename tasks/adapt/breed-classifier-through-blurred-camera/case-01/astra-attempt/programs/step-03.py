# WHY: Inspect spatial weight patterns and their color decomposition; this does not evaluate a network.
import numpy as np
z=np.load("/work/source_weights.npz")
k=z["conv1_w"]
for i in range(32):
    print(i, np.round(k[i].sum(0),3).tolist())
lum=k.sum(1)/np.sqrt(3)
chrom=k-np.mean(k,axis=1,keepdims=True)
print("luminance energy fraction", (lum*lum).sum()/(k*k).sum())
print("channel covariance of conv1 coefficients:\n",np.einsum("oihw,ojhw->ij",k,k))
