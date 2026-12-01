# WHY: Examine weight tensors and downstream channel norms; no images or network evaluations are used.
import numpy as np
W=np.load("/work/source_weights.npz")
w=W["conv1_w"]
lum=w.sum(axis=1)
chrom=w-lum[:,None]/3
print("channel | norm | luminance fraction | conv2 input norm | spatial DC norm")
c2=np.linalg.norm(W["conv2_w"].transpose(1,0,2,3).reshape(32,-1),axis=1)
for o in range(32):
    print(o, round(np.linalg.norm(w[o]),3),
          round(np.sum(lum[o]**2)/(3*np.sum(w[o]**2)),3),
          round(c2[o],3), round(np.linalg.norm(w[o].sum(axis=(1,2))),3))
print("luminance kernels (sum over RGB):")
for o in range(32):
    print(o, np.array2string(lum[o],precision=3,suppress_small=True))
print("selected full kernels:")
for o in [0,1,6,7,8,16,23,27]:
    print(o, np.array2string(w[o],precision=3,suppress_small=True))
print("cosine correlations of input-channel coefficient vectors:")
a=w.transpose(1,0,2,3).reshape(3,-1)
print(a@a.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)))
print("neighbour-column kernel coefficient correlations:")
a=w.transpose(3,0,1,2).reshape(5,-1)
print(np.round(a@a.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)),3))
