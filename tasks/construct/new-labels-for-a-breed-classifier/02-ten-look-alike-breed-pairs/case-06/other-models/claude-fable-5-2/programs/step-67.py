# WHY: write the chosen design (C7) to /work/answer.npz and check, using only EXECUTE-returned logits, that the returned C7 logits equal 0.25*(returned pair-mean candidate) + 0.75*(returned unit-wise-max candidate) as the design implies
import numpy as np
W2 = np.asarray(W['fc2_w'], dtype=np.float64); b2 = np.asarray(W['fc2_b'], dtype=np.float64)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
new_w = np.stack([0.875*np.maximum(W2[a], W2[b]) + 0.125*np.minimum(W2[a], W2[b]) for a, b in pairs], 0).astype(np.float64)
new_b = np.array([0.875*max(b2[a], b2[b]) + 0.125*min(b2[a], b2[b]) for a, b in pairs], dtype=np.float64)
np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
chk = np.load('/work/answer.npz'); c7 = np.load('/work/cand_q75.npz')
print("answer shapes/dtypes:", chk['new_fc2_w'].shape, chk['new_fc2_w'].dtype, chk['new_fc2_b'].shape, chk['new_fc2_b'].dtype, " files:", chk.files)
print("identical to the tested C7 file:", np.array_equal(chk['new_fc2_w'], c7['new_fc2_w']) and np.array_equal(chk['new_fc2_b'], c7['new_fc2_b']))
print("finite:", np.isfinite(new_w).all() and np.isfinite(new_b).all(), " max |w| %.4f  max |b| %.4f" % (np.abs(new_w).max(), np.abs(new_b).max()))
C0 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_mean__outputs'] for p in range(12, 16)], 0)
C3 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_emax__outputs'] for p in range(16, 20)], 0)
C7 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_q75__outputs'] for p in range(24, 28)], 0)
print("max |returned C7 - (0.25*returned C0 + 0.75*returned C3)| over 64 probes x 10 classes: %.2e" % np.abs(C7 - (0.25*C0 + 0.75*C3)).max())
print("row norms:", np.linalg.norm(new_w, axis=1))
print("bias:", new_b)
