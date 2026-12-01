# WHY: Measure filter structure and downstream weight norms, using weights only.
import numpy as np
W = np.load("/work/source_weights.npz")
w = W["conv1_w"]
b = W["conv1_b"]
lum = w.sum(axis=1, keepdims=True)/3
chrom = w-lum
colmean = w.mean(axis=(2,3),keepdims=True)
high = w-colmean
consumer = np.linalg.norm(W["conv2_w"].transpose(1,0,2,3).reshape(32,-1),axis=1)
x = np.arange(-2,3)[None,None,None,:]
y = np.arange(-1,2)[None,None,:,None]
print("filter | bias | luminance norm | chromatic norm | spatial DC norm | highpass norm | conv2 consumer norm")
for i in range(32):
    print(i, *np.round([b[i], np.sqrt(3)*np.linalg.norm(lum[i]),
                       np.linalg.norm(chrom[i]), np.sqrt(15)*np.linalg.norm(colmean[i]),
                       np.linalg.norm(high[i]), consumer[i]],3))
print("Horizontal and vertical first moments, channel summed:")
print(np.round(np.stack([(w*x).sum(axis=(1,2,3)),(w*y).sum(axis=(1,2,3))],1),3))
for i in [0,2,4,6,7,9,11,12,19,23,27,28]:
    print("\nFILTER",i)
    print(np.round(w[i],3))
