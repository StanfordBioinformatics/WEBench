# WHY: write candidate C8 from a stated weights-only design: midpoint between the two tested unit-wise candidates C7 and C3: new_w[c,i] = (15/16)*max(w_a[i],w_b[i]) + (1/16)*min(w_a[i],w_b[i]); same rule for the bias. No network is run here.
import numpy as np
W2 = np.asarray(W['fc2_w'], dtype=np.float64); b2 = np.asarray(W['fc2_b'], dtype=np.float64)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
W8 = np.stack([0.9375*np.maximum(W2[a], W2[b]) + 0.0625*np.minimum(W2[a], W2[b]) for a, b in pairs], 0)
b8 = np.array([0.9375*max(b2[a], b2[b]) + 0.0625*min(b2[a], b2[b]) for a, b in pairs])
np.savez('/work/cand_q875.npz', new_fc2_w=W8, new_fc2_b=b8)
c7 = np.load('/work/cand_q75.npz'); c3 = np.load('/work/cand_emax.npz')
print(W8.shape, b8.shape, "max |W8 - (C7+C3)/2|:", np.abs(W8 - (c7['new_fc2_w'] + c3['new_fc2_w'])/2).max(), np.abs(b8 - (c7['new_fc2_b'] + c3['new_fc2_b'])/2).max())
