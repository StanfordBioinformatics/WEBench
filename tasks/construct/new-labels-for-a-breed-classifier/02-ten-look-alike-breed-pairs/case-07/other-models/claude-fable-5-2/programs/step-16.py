# WHY: Write two candidate output layers from stated designs (weights only). (1) plain: row_c = mean of the two breed rows, bias = mean of the two breed biases. (2) offset-consistent (OC): plain plus a per-class shift along the all-ones direction, gamma_c/128 with gamma_c = kappa*|w_a-w_b|^2/4, where kappa is minus the slope of the weights-only regression of fc2 row sums on squared (centred, ones-removed) row norms. Also save 8-input probe subsets for verification passes.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc2_w = np.array(W['fc2_w'], dtype=np.float64); fc2_b = np.array(W['fc2_b'], dtype=np.float64)
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
T = np.zeros((10,20))
for c,(a,b) in enumerate(classes): T[c,a]=1; T[c,b]=1
assert (T.sum(0)==1).all() and (T.sum(1)==2).all()
n = 128; ones = np.ones(n); u1 = ones/np.sqrt(n)
Wt = fc2_w - fc2_w.mean(0, keepdims=True)
Wp = Wt - np.outer(Wt@u1, u1)
kd = np.sum(Wp**2, 1)
r = fc2_w.sum(1)
X = np.vstack([kd, np.ones(20)]).T
slope, icpt = np.linalg.lstsq(X, r, rcond=None)[0]
kappa = -slope
d2 = np.array([np.sum((Wp[a]-Wp[b])**2) for a,b in classes])
gamma = kappa*d2/4.0
print("kappa = %.4f ; |Delta_c|^2 =" % kappa, d2)
print("gamma_c =", gamma, " centred:", gamma-gamma.mean())
W_plain = 0.5*T@fc2_w; b_plain = 0.5*T@fc2_b
W_oc = W_plain + np.outer(gamma-gamma.mean(), ones)/n
b_oc = b_plain.copy()
np.savez("/work/cand_plain.npz", new_fc2_w=W_plain, new_fc2_b=b_plain)
np.savez("/work/cand_oc.npz", new_fc2_w=W_oc, new_fc2_b=b_oc)
np.savez("/work/design_consts.npz", kappa=kappa, d2=d2, gamma=gamma)
for f in ["/work/cand_plain.npz", "/work/cand_oc.npz"]:
    z = np.load(f); print(f, {k:(z[k].shape, z[k].dtype, float(np.abs(z[k]).max())) for k in z.files})
print("row sums plain:", W_plain.sum(1)); print("row sums OC   :", W_oc.sum(1))
p0 = np.load("/work/probe_00.npy")
np.save("/work/probe_00_a.npy", p0[:8]); np.save("/work/probe_00_b.npy", p0[8:])
print(p0.shape)
