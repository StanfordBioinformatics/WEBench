# WHY: (fixed) Weight-only head analysis: fc1_w spectrum vs random, and each output unit's
# effective readout direction in g-space.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc1w = np.asarray(W['fc1_w']); fc2w=np.asarray(W['fc2_w'])
s = np.linalg.svd(fc1w, compute_uv=False)
print("fc1_w mean %.4f std %.4f  E[w^4]/E[w^2]^2 = %.3f"%(fc1w.mean(), fc1w.std(), (fc1w**4).mean()/(fc1w**2).mean()**2))
print("SVs first 10:", np.round(s[:10],3), " last 5:", np.round(s[-5:],4))
D = fc2w @ fc1w
print("\nEffective d_u norms:", np.round(np.linalg.norm(D,axis=1),3))
for u in range(12):
    d = D[u]; pr = (d**2).sum()**2/((d**4).sum()+1e-12)
    o = np.argsort(-np.abs(d))[:6]
    print(f"unit {u}: PR={pr:.1f} top {[(int(c), round(float(d[c]),3)) for c in o]}")
n = np.linalg.norm(D,axis=1,keepdims=True); C=(D/n)@(D/n).T
print("\ncosine sim of effective readouts:")
print(np.round(C,2))
print("\nfc2_w entry stats: mean %.4f std %.4f"%(fc2w.mean(), fc2w.std()))
print("fc2_w row vs column means:", np.round(fc2w.mean(1),4), np.round(fc2w.mean(0),4))
