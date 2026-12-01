# WHY: write the tilted elementwise-max candidate K3t (delta=0.05, chosen a priori from the gate-margin analysis) for stage-2 comparison via EXECUTE
import numpy as np
fc2_w = np.array(W['fc2_w'], dtype=np.float64); fc2_b = np.array(W['fc2_b'], dtype=np.float64); red = np.array(W['redirect']).astype(int)
def build(lam=0.0, delta=0.0):
    Wn = np.zeros((20,128)); bn = np.zeros(20)
    for p,(s,t) in enumerate(red):
        row = (1+delta)*fc2_w[t] + (1-delta)*fc2_w[s] + lam*np.abs(fc2_w[s]-fc2_w[t])
        b = (1+delta)*fc2_b[t] + (1-delta)*fc2_b[s] + lam*abs(fc2_b[s]-fc2_b[t])
        Wn[t] = row; bn[t] = b
        Wn[s] = row; bn[s] = b - 1000.0
    return Wn, bn
Wn,bn = build(1.0, 0.05)
np.savez('/work/cand_K3t.npz', new_fc2_w=Wn, new_fc2_b=bn)
# consistency of the stored K3 file with the formula 2*max(w_s,w_t)
K3 = np.load('/work/cand_K3.npz')
chk = max(np.abs(K3['new_fc2_w'][t] - 2*np.maximum(fc2_w[s],fc2_w[t])).max() for s,t in red)
print('K3 rows equal 2*elementwise max: max dev %.2e' % chk)
print('K3t saved', Wn.shape, bn.shape, 'max|w| %.3f' % np.abs(Wn).max())
