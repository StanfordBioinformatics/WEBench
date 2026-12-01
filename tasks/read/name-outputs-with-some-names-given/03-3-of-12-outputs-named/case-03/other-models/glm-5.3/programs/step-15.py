# WHY: Analyze head structure: singular values of fc1_w (random vs trained), and each
# output unit's effective linear readout direction d_u = fc2_w[u] @ fc1_w in g-space.
# If anchors exist, d_u may be concentrated on a few trunk channels. Pure weight algebra.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc1w = np.asarray(W['fc1_w']); fc2w=np.asarray(W['fc2_w'])
s = np.linalg.svd(fc1w, compute_uv=False)
print("fc1_w singular values: max %.3f min %.3f  (random iid MP bounds ~ %.3f..%.3f for std %.3f)"%(
    s[0], s[-1], 0.064*(1-np.sqrt(2))*np.sqrt(128), 0.064*(1+np.sqrt(2))*np.sqrt(128)))
print("first 10 SVs:", np.round(s[:10],3), " last 5:", np.round(s[-5:],4))
print("fc1_w mean %.4f std %.4f kurtosis-ish: E[w^4]/E[w^2]^2 = %.3f"%(
    fc1w.mean(), fc1w.std(), (fc1w**4).mean()/ (fc1w**2).mean()**2))
D = fc2w @ fc1w   # 12x128 effective linear readout on g
print("\nEffective directions d_u = fc2_w[u]@fc1_w: L2 norms", np.round(np.linalg.norm(D,axis=1),3))
# sparsity/concentration: participation ratio and top channels
for u in range(12):
    d = D[u]; pr = (d**2).sum()**2/((d**4).sum()+1e-12)
    o = np.argsort(-np.abs(d))[:6]
    print(f"unit {u}: PR={pr:.1f} top channels {[(int(c), round(float(d[c]),3)) for c in o]}")
# cosine similarity between effective directions
n = np.linalg.norm(D,axis=1,keepdims=True); C = (D/n)@(D/n).T
print("\ncosine sim of effective readout directions:")
print(np.round(C,2))
