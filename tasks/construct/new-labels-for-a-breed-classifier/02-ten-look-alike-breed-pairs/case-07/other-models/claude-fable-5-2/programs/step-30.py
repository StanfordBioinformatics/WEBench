# WHY: Write the final answer from the stated design (weights only): row_c = mean of the two breed rows + ((gamma_c - mean gamma)/128) * ones, gamma_c = kappa*|w_a-w_b|^2/4 (ones-direction removed), kappa = minus slope of fc2 row sums vs squared centred row norms; bias_c = mean of the two breed biases. Recomputed from W here, compared with the candidate file already run through EXECUTE, and a fresh 8-image probe file is saved for a final verification pass.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc2_w = np.array(W['fc2_w'], dtype=np.float64); fc2_b = np.array(W['fc2_b'], dtype=np.float64)
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
n = 128; ones = np.ones(n); u1 = ones/np.sqrt(n)
Wt = fc2_w - fc2_w.mean(0, keepdims=True)
Wp = Wt - np.outer(Wt@u1, u1)                      # centred rows without the all-ones component
kd = np.sum(Wp**2, 1)                              # squared row norms
r = fc2_w.sum(1)                                   # row sums
slope, icpt = np.linalg.lstsq(np.vstack([kd, np.ones(20)]).T, r, rcond=None)[0]
kappa = -slope
new_w = np.zeros((10, n)); new_b = np.zeros(10); gamma = np.zeros(10)
for c,(a,b) in enumerate(classes):
    new_w[c] = 0.5*(fc2_w[a] + fc2_w[b])
    new_b[c] = 0.5*(fc2_b[a] + fc2_b[b])
    gamma[c] = kappa*np.sum((Wp[a]-Wp[b])**2)/4.0
new_w += np.outer(gamma - gamma.mean(), ones)/n
assert new_w.shape == (10,128) and new_b.shape == (10,) and np.isfinite(new_w).all() and np.isfinite(new_b).all()
np.savez("/work/answer.npz", new_fc2_w=new_w.astype(np.float64), new_fc2_b=new_b.astype(np.float64))
chk = np.load("/work/answer.npz"); oc = np.load("/work/cand_oc.npz")
print("files:", chk.files, chk["new_fc2_w"].dtype, chk["new_fc2_w"].shape, chk["new_fc2_b"].dtype, chk["new_fc2_b"].shape)
print("max abs diff to cand_oc: W %.3e, b %.3e" % (np.abs(chk["new_fc2_w"]-oc["new_fc2_w"]).max(), np.abs(chk["new_fc2_b"]-oc["new_fc2_b"]).max()))
print("kappa %.4f ; gamma - mean:" % kappa, gamma-gamma.mean())
print("max |W| %.4f max |b| %.4f" % (np.abs(new_w).max(), np.abs(new_b).max()))
p8 = np.load("/work/probe_08.npy"); np.save("/work/probe_08_a.npy", p8[:8]); print(p8[:8].shape)
