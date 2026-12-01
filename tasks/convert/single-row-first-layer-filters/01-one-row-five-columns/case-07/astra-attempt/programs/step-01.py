# WHY: Inspect only supplied weights to guide an analytic 3-row to 1-row conversion.
import numpy as np
print(type(W))
print(list(W.keys()))
w=np.asarray(W["conv1_w"])
b=np.asarray(W["conv1_b"])
print("conv1 bias:", b)
print("row norms:", np.linalg.norm(w,axis=(1,3)) if False else np.sqrt(np.sum(w*w,axis=(0,1,3))))
print("total norm:", np.linalg.norm(w))
print("sum-row norm:", np.linalg.norm(w.sum(axis=2)))
print("centre-row norm:", np.linalg.norm(w[:,:,1,:]))
print("row correlations:")
r=w.transpose(2,0,1,3).reshape(3,-1)
print(r@r.T/np.sqrt(np.outer(np.sum(r*r,axis=1),np.sum(r*r,axis=1))))
print("per filter: bias, norm, row-sum norm, RGB/DC sum, next-layer norm")
for i in range(32):
    print(i, np.round([b[i],np.linalg.norm(w[i]), np.linalg.norm(w[i].sum(axis=1)), w[i].sum(), np.linalg.norm(W["conv2_w"][:,i])],5))
print("First-layer kernels:")
for i in range(32):
    print(i, np.round(w[i],4))
