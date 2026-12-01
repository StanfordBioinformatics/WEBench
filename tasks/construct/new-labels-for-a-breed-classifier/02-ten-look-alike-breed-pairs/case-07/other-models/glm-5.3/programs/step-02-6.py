# WHY: Within-pair vs cross-pair row cosine similarity of the source head — evidence
# that the class pairs are look-alikes and the sum rule is a sensible class score.
import numpy as np
fc2_w = np.load("/work/fc2_w.npy")
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
n = np.linalg.norm(fc2_w, axis=1); C = (fc2_w@fc2_w.T)/np.outer(n,n)
w = [round(float(C[a,b]),2) for a,b in pairs]
off = C[np.triu_indices(20,1)]
print("within:", w, "cross_mean:", round(float(off.mean()),2), "cross_max:", round(float(off.max()),2))
