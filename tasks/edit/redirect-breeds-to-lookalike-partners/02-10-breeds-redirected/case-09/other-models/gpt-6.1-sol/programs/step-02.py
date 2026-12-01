# WHY: Inspect supplied weights and class-row geometry without running the network.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.asarray(W["fc2_w"], dtype=np.float64)
b=np.asarray(W["fc2_b"], dtype=np.float64)
R=np.asarray(W["redirect"],dtype=int)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("redirect:\n",R)
print("fc2 row norms:", np.linalg.norm(A,axis=1))
print("fc2 bias:", b)
print("column mean norm:", np.linalg.norm(A.mean(axis=0)))
Ac=A-A.mean(axis=0)
cos=Ac@Ac.T/np.outer(np.linalg.norm(Ac,axis=1),np.linalg.norm(Ac,axis=1))
print("centered cosine:\n",cos)
print("pair norms, cosine:")
for s,t in R:
    print(s,t,np.linalg.norm(Ac[s]),np.linalg.norm(Ac[t]),cos[s,t],np.linalg.norm(Ac[s]-Ac[t]))
for name in ["fc1_w","fc1_b","attn_q"]:
    a=np.asarray(W[name])
    print(name,a.shape,"min/max/mean/std",a.min(),a.max(),a.mean(),a.std())
print("fc1 singular values:",np.linalg.svd(np.asarray(W["fc1_w"]),compute_uv=False))
np.savez("/work/weights_analysis.npz", **{k:np.asarray(v) for k,v in W.items()})
