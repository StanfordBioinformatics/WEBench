# WHY: write candidate C3 from a stated weights-only design: unit-wise disjunction, new_w[c,i] = max(w_a[i], w_b[i]), new_b[c] = max(b_a, b_b); since h >= 0 this upper-bounds max(z_a, z_b). No network is run here.
import numpy as np
W2 = np.asarray(W['fc2_w'], dtype=np.float64); b2 = np.asarray(W['fc2_b'], dtype=np.float64)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
Wm = np.stack([np.maximum(W2[a], W2[b]) for a, b in pairs], 0)
bm = np.array([max(b2[a], b2[b]) for a, b in pairs])
np.savez('/work/cand_emax.npz', new_fc2_w=Wm, new_fc2_b=bm)
print(Wm.shape, bm.shape, np.linalg.norm(Wm, axis=1))
print("L1 norm of half pair differences (extra weight added to the pair mean):", np.array([0.5*np.abs(W2[a]-W2[b]).sum() for a, b in pairs]))
