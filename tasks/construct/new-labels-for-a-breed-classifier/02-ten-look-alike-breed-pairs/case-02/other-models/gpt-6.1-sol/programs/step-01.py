# WHY: Inspect supplied weight arrays and head geometry without running the network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
fb = np.asarray(W["fc1_b"], dtype=np.float64)
pairs = np.array([[6,8],[13,15],[7,18],[2,4],[12,17],[11,19],[14,16],[3,5],[9,10],[0,1]])
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
Ac = A-A.mean(axis=0)
print("fc2 biases:", np.round(b,4))
print("fc2 row norms:", np.round(np.linalg.norm(A,axis=1),4))
print("fc2 centered norms:", np.round(np.linalg.norm(Ac,axis=1),4))
print("fc2 common-mode norm:", np.linalg.norm(A.mean(axis=0)))
print("fc1 bias:", "min,max,mean,std", fb.min(),fb.max(),fb.mean(),fb.std())
print("fc1 row norms:", np.round(np.linalg.norm(F,axis=1),3))
print("fc1 sv:",np.round(np.linalg.svd(F,compute_uv=False),3))
for c,(i,j) in enumerate(pairs):
    u,v=Ac[i],Ac[j]
    m=(u+v)/2
    d=(u-v)/2
    print(c,(i,j),"cosine",np.dot(u,v)/np.linalg.norm(u)/np.linalg.norm(v),
          "mean norm",np.linalg.norm(m),"diff norm",np.linalg.norm(d),
          "bias mean,diff",(b[i]+b[j])/2,(b[i]-b[j])/2)
print("conv mean/std, bias min,max,mean,std:")
for k in range(1,7):
    w=np.asarray(W[f"conv{k}_w"])
    bb=np.asarray(W[f"conv{k}_b"])
    print(k,w.mean(),w.std(),bb.min(),bb.max(),bb.mean(),bb.std())
