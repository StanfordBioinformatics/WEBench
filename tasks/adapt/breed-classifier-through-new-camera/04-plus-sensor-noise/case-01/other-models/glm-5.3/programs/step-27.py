# WHY: Compute the mean of the gamma-linearisation residual E[r] per channel under the mid-grey intensity
# distribution (and under broader distributions for comparison), and build a bias-corrected variant of the
# winning candidate w04sx1: conv1_b' = conv1_b - K E[r] (removes the systematic offset of the Wiener estimate).
import numpy as np
base = np.load('/work/base.npz')
cand = np.load('/work/cand_w04sx1.npz')
gam = base['cam_gamma']
K = cand['conv1_w'].reshape(32, 45)   # rows: outputs; cols: c*15+kh*5+kw
b1 = base['conv1_b'].copy()

vv = np.linspace(0.001, 0.999, 200001)
yp = 2*(2*vv[:,None])**gam[None,:] - 2
xp = 4*(vv-0.5)
def stats(wt):
    wt = wt/wt.sum()
    beta = (wt[:,None]*yp*xp[:,None]).sum(0)/((wt*xp**2).sum())
    r = yp - beta[None,:]*xp[:,None]
    return beta, (wt[:,None]*r).sum(0), np.sqrt((wt[:,None]*r**2).sum(0))
dists = {'med': np.exp(-0.5*((vv-0.5)/0.25)**2),
         'unif': np.ones_like(vv),
         'broad': np.exp(-0.5*((vv-0.5)/0.35)**2)}
for k, wt in dists.items():
    beta, mr, sr = stats(wt)
    print('%s: beta=%s  E[r]=%s  sd[r]=%s' % (k, np.round(beta,4), np.round(mr,4), np.round(sr,4)))

# bias correction using the med distribution (matches the design beta)
beta_med, Er_med, _ = stats(dists['med'])
# E[r] is per camera channel c; the Wiener K has 45 inputs (c,kh,kw) -> subtract sum over taps of K * E[r_c]
Er_full = np.concatenate([np.full(15, Er_med[c]) for c in range(3)])   # length 45
bias_shift = K @ Er_full                                                # [32]
print('K E[r] per output channel: mean %.4f, absmax %.4f' % (bias_shift.mean(), np.abs(bias_shift).max()))
print('conv1_b std %.3f, |shift|/|b1| median %.3f' % (b1.std(), np.median(np.abs(bias_shift)/np.abs(b1))))

names = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
         'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']
d = {n: cand[n].astype(np.float64) for n in names}
d['conv1_b'] = (b1 - bias_shift).astype(np.float64)
np.savez('/work/cand_w04bc.npz', **d)
print('saved cand_w04bc (w04sx1 with bias correction)')
# also a half-strength correction as a robustness variant
d2 = {n: cand[n].astype(np.float64) for n in names}
d2['conv1_b'] = (b1 - 0.5*bias_shift).astype(np.float64)
np.savez('/work/cand_w04bc5.npz', **d2)
print('saved cand_w04bc5 (half correction)')
