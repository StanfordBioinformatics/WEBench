# WHY: Inspect the supplied arrays and weight-only class geometry, without evaluating the network.
import numpy as np, os
print(type(W), sorted(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",round(float(a.min()),4),round(float(a.max()),4),
          "mean/sd",round(float(a.mean()),5),round(float(a.std()),5))
os.makedirs('/work',exist_ok=True)
np.savez('/work/weights_copy.npz', **{k:np.asarray(W[k]) for k in W})
A=np.asarray(W['fc2_w'])
print("fc2 Gram cosine")
print(np.round((A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
print("fc2 bias",W['fc2_b'])
B=A@np.asarray(W['fc1_w'])
print("composed head cosine")
print(np.round((B@B.T)/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)),3))
print("fc1 bias",np.round(W['fc1_b'],3))
