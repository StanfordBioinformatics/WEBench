# WHY: Measure only kernel statistics, including colour/DC structure and conv2's use of each conv1 channel.
import numpy as np
z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
b = z["conv1_b"]
q = np.array([[1,1,1],[1,-1,0],[1,1,-2]], dtype=float)
q /= np.linalg.norm(q, axis=1, keepdims=True)
wc = np.einsum("kc,ocuv->okuv", q, w)
dc = w.sum(axis=(2,3))
ac = wc - wc.mean(axis=(2,3),keepdims=True)
nextnorm = np.linalg.norm(z["conv2_w"].transpose(1,0,2,3).reshape(32,-1),axis=1)
print("ch | RGB DC sums | luma/chroma squared norms | luma/chroma AC squared norms | next norm")
for o in range(32):
    print(o, np.round(dc[o],3),
          np.round((wc[o]**2).sum(axis=(1,2)),3),
          np.round((ac[o]**2).sum(axis=(1,2)),3),
          round(float(nextnorm[o]),3))
print("Global colour Gram:")
print(np.round(np.einsum("ocuv,oduv->cd",w,w),3))
print("Nearest horizontal kernel correlation:", np.sum(w[:,:,:,:-1]*w[:,:,:,1:])/np.sum(w[:,:,:,:-1]**2))
print("Nearest vertical kernel correlation:", np.sum(w[:,:,:-1,:]*w[:,:,1:,:])/np.sum(w[:,:,:-1,:]**2))
print("Other layer norms and bias ranges:")
for i in range(2,7):
    a=z[f"conv{i}_w"]; bb=z[f"conv{i}_b"]
    print(i, "weight norm",np.linalg.norm(a), "bias range", bb.min(),bb.max())
