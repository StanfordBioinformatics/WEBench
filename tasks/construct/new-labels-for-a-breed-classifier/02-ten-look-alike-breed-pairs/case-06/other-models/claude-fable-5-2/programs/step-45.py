# WHY: write candidate C7 from a stated weights-only design: midpoint between C4 (bracket midpoint) and C3 (unit-wise max): new_w[c,i] = 0.875*max(w_a[i],w_b[i]) + 0.125*min(w_a[i],w_b[i]); same rule for the bias. No network is run here.
import numpy as np
W2 = np.asarray(W['fc2_w'], dtype=np.float64); b2 = np.asarray(W['fc2_b'], dtype=np.float64)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
W7 = np.stack([0.875*np.maximum(W2[a], W2[b]) + 0.125*np.minimum(W2[a], W2[b]) for a, b in pairs], 0)
b7 = np.array([0.875*max(b2[a], b2[b]) + 0.125*min(b2[a], b2[b]) for a, b in pairs])
np.savez('/work/cand_q75.npz', new_fc2_w=W7, new_fc2_b=b7)
chk = np.stack([(W2[a] + W2[b])/2 + 0.75*np.abs(W2[a] - W2[b])/2 for a, b in pairs], 0)
print(W7.shape, b7.shape, np.abs(W7 - chk).max(), b7)
