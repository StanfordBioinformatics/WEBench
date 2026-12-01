# WHY: Inspect weight-only structure to identify a valid compression mechanism.
import numpy as np
print(type(W))
print(list(W.keys()))
K = np.asarray(W["conv6_w"], dtype=np.float64)
s = W["bn6_gamma"] / np.sqrt(W["bn6_var"] + 1e-5)
K = K * s[:,None,None,None]
b = s * (W["conv6_b"] - W["bn6_mean"]) + W["bn6_beta"]
A = np.asarray(W["fc1_w"], dtype=np.float64)
F = K.reshape(128,-1)
for name, x in [("folded filter",F),("fc1",A),("fc2",W["fc2_w"])]:
    sv = np.linalg.svd(x,compute_uv=False)
    print(name, "shape",x.shape, "norm",np.linalg.norm(x))
    print("singular values",np.round(sv,5))
print("filter norms",np.round(np.linalg.norm(F,axis=1),4))
print("folded biases",np.round(b,4))
print("bn6 gamma",np.round(W["bn6_gamma"],4))
print("bn6 beta",np.round(W["bn6_beta"],4))
print("fc1 bias",np.round(W["fc1_b"],4))
N = F/np.linalg.norm(F,axis=1,keepdims=True)
C=N@N.T
np.fill_diagonal(C,-np.inf)
print("max cosine sorted",np.round(np.sort(C.max(axis=1)),5))
np.savez("/work/folded.npz",K=K,b=b,A=A,d=W["fc1_b"],B=W["fc2_w"],e=W["fc2_b"])
