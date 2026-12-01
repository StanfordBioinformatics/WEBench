# WHY: Inspect supplied weight shapes and pairwise head geometry; no network is run.
import numpy as np
print("keys:", list(W.keys()))
for k in ("fc1_w","fc1_b","fc2_w","fc2_b","attn_q"):
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
A=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
pairs=np.array([[10,11],[5,6],[14,19],[15,17],[3,4],[0,1],[16,18],[8,9],[12,13],[2,7]])
C=A-A.mean(axis=0)
G=C@C.T
print("biases:", np.round(b,4))
print("centered row norms:",np.round(np.sqrt(np.diag(G)),4))
print("cosine matrix:")
print(np.round(G/np.sqrt(np.outer(np.diag(G),np.diag(G))),2))
for p in pairs:
    x,y=C[p]
    print("pair",p,"cos",np.dot(x,y)/np.linalg.norm(x)/np.linalg.norm(y),
          "mean norm",np.linalg.norm((x+y)/2),"difference norm",np.linalg.norm(x-y),
          "mean bias",b[p].mean())
print("head singular values:",np.round(np.linalg.svd(C,compute_uv=False),4))
print("fc1 bias:",np.round(W["fc1_b"],3))
np.savez("/work/source_head.npz", fc1_w=W["fc1_w"], fc1_b=W["fc1_b"],
         fc2_w=A, fc2_b=b, pairs=pairs)
