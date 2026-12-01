# WHY: write the final answer: K7 rows (elementwise max of the two partner rows minus a flat offset removing half the mean slack measured on probes) plus a small tilt toward the target row; redirected units copy their target row with bias lowered by 1000
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=220)
Hh = np.concatenate([np.load(f'/work/pass_{i}.npz')['source__fc1'] for i in range(1,7)]).astype(np.float64)   # the 96 first-set probes (same constants as tested K7)
m = Hh.mean(0); Lbar = Hh.sum(1).mean()
fc2_w = np.array(W['fc2_w'], dtype=np.float64); fc2_b = np.array(W['fc2_b'], dtype=np.float64); red = np.array(W['redirect']).astype(int)
delta = 0.045
Wn = np.zeros((20,128), dtype=np.float64); bn = np.zeros(20, dtype=np.float64); cs=[]
for p,(s,t) in enumerate(red):
    ad = np.abs(fc2_w[s]-fc2_w[t])
    c = 0.5*(ad@m)/Lbar
    row = (1+delta)*fc2_w[t] + (1-delta)*fc2_w[s] + ad - c        # = 2*max(w_s,w_t) + delta*(w_t-w_s) - c
    b = (1+delta)*fc2_b[t] + (1-delta)*fc2_b[s] + abs(fc2_b[s]-fc2_b[t])
    Wn[t]=row; bn[t]=b
    Wn[s]=row; bn[s]=b-1000.0
    cs.append(c)
np.savez('/work/answer.npz', new_fc2_w=Wn, new_fc2_b=bn)
K7 = np.load('/work/cand_K7.npz')
dev = max(np.abs(Wn[t] - (K7['new_fc2_w'][t] + delta*(fc2_w[t]-fc2_w[s]))).max() for s,t in red)
print('answer rows = K7 rows + delta*(w_t - w_s): max dev %.2e' % dev)
print('flat offsets c_p:', np.array(cs))
print('shapes', Wn.shape, bn.shape, Wn.dtype, bn.dtype, 'finite', np.isfinite(Wn).all() and np.isfinite(bn).all(), 'max|w| %.3f max|b| %.1f' % (np.abs(Wn).max(), np.abs(bn).max()))
print('target-unit biases:', bn[red[:,1]]); print('redirected-unit biases:', bn[red[:,0]])
print('rows of redirected units identical to target rows:', all(np.array_equal(Wn[s],Wn[t]) for s,t in red))
