# WHY: Inspect supplied weight tensors and the breed-head geometry without running the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
V=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
long=np.array([1,4,9,10,11,12,14,15,17,19])
short=np.array([0,2,3,5,6,7,8,13,16,18])
Vc=V-V.mean(axis=0)
s=np.linalg.svd(Vc,compute_uv=False)
print("fc2 centered singular values",s)
print("row norms",np.linalg.norm(V,axis=1))
print("centered row norms",np.linalg.norm(Vc,axis=1))
print("fc2 biases",b)
print("fc1 biases",W["fc1_b"])
print("fc1 row norms",np.linalg.norm(W["fc1_w"],axis=1))
print("group contrast norm",np.linalg.norm(V[long].mean(axis=0)-V[short].mean(axis=0)))
print("group bias contrast",b[long].mean()-b[short].mean())
print("group Gram")
K=Vc@Vc.T
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print(K)
