# WHY: write the final design (C8: per-unit weight 15/16*max + 1/16*min of the two breed weights; same rule for the bias) to /work/answer.npz and confirm it is identical to the tested candidate file
import numpy as np
W2 = np.asarray(W['fc2_w'], dtype=np.float64); b2 = np.asarray(W['fc2_b'], dtype=np.float64)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
new_w = np.stack([0.9375*np.maximum(W2[a], W2[b]) + 0.0625*np.minimum(W2[a], W2[b]) for a, b in pairs], 0).astype(np.float64)
new_b = np.array([0.9375*max(b2[a], b2[b]) + 0.0625*min(b2[a], b2[b]) for a, b in pairs], dtype=np.float64)
np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
chk = np.load('/work/answer.npz'); c8 = np.load('/work/cand_q875.npz')
print("files:", chk.files, chk['new_fc2_w'].shape, chk['new_fc2_w'].dtype, chk['new_fc2_b'].shape, chk['new_fc2_b'].dtype)
print("identical to tested C8 file:", np.array_equal(chk['new_fc2_w'], c8['new_fc2_w']) and np.array_equal(chk['new_fc2_b'], c8['new_fc2_b']))
print("finite:", bool(np.isfinite(new_w).all() and np.isfinite(new_b).all()), " max |w| %.4f, max |b| %.4f" % (np.abs(new_w).max(), np.abs(new_b).max()))
for c, (a, b) in enumerate(pairs):
    print("class %d <- breed units %d,%d  row norm %.3f  bias %+.4f" % (c, a, b, np.linalg.norm(new_w[c]), new_b[c]))
