# WHY: write candidate C4 from a stated weights-only design: midpoint between the lower bound (pair mean) and the upper bound (unit-wise max) of the pair maximum: new_w[c,i] = 0.75*max(w_a[i],w_b[i]) + 0.25*min(w_a[i],w_b[i]); same rule for the bias. No network is run here.
import numpy as np
W2 = np.asarray(W['fc2_w'], dtype=np.float64); b2 = np.asarray(W['fc2_b'], dtype=np.float64)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
def soft_or(theta):
    Wn = np.stack([(W2[a] + W2[b])/2 + theta*np.abs(W2[a] - W2[b])/2 for a, b in pairs], 0)
    bn = np.array([(b2[a] + b2[b])/2 + theta*abs(b2[a] - b2[b])/2 for a, b in pairs])
    return Wn, bn
W4, b4 = soft_or(0.5)
np.savez('/work/cand_mid.npz', new_fc2_w=W4, new_fc2_b=b4)
chk = np.stack([0.75*np.maximum(W2[a], W2[b]) + 0.25*np.minimum(W2[a], W2[b]) for a, b in pairs], 0)
print("max |W4 - (0.75 max + 0.25 min)|:", np.abs(W4 - chk).max(), W4.shape, b4.shape, b4)
