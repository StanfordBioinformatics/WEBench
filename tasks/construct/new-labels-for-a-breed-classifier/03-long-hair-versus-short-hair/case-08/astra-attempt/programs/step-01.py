# WHY: Inspect supplied weight tensors and breed-head geometry; this does not run the network.
import numpy as np
print("Available:", list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    a=np.asarray(W[name])
    print(name, a.shape, "min/max", (a.min(),a.max()), "norm", np.linalg.norm(a))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
long=np.array([4,5,10,11,12,13,14,16,17,19])
short=np.array([0,1,2,3,6,7,8,9,15,18])
C=F-F.mean(axis=0)
s=np.linalg.svd(C,compute_uv=False)
print("Centered head singular values:",s)
print("Class weight norms:",np.linalg.norm(F,axis=1))
print("Class biases:",b)
print("Head column mean norm:",np.linalg.norm(F.mean(axis=0)))
print("Coat contrast norm:",np.linalg.norm(F[long].mean(0)-F[short].mean(0)))
np.savez("/work/supplied_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
