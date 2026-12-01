# WHY: write the tilted midpoint candidate K2t (lambda=0.5, delta=0.05) so its behaviour can be measured on the remaining probes
import numpy as np
fc2_w = np.array(W['fc2_w'], dtype=np.float64); fc2_b = np.array(W['fc2_b'], dtype=np.float64); red = np.array(W['redirect']).astype(int)
lam, delta = 0.5, 0.05
Wn = np.zeros((20,128)); bn = np.zeros(20)
for p,(s,t) in enumerate(red):
    row = (1+delta)*fc2_w[t] + (1-delta)*fc2_w[s] + lam*np.abs(fc2_w[s]-fc2_w[t])
    b = (1+delta)*fc2_b[t] + (1-delta)*fc2_b[s] + lam*abs(fc2_b[s]-fc2_b[t])
    Wn[t] = row; bn[t] = b
    Wn[s] = row; bn[s] = b - 1000.0
np.savez('/work/cand_K2t.npz', new_fc2_w=Wn, new_fc2_b=bn)
print('K2t saved', Wn.shape, bn.shape, Wn.dtype, 'max|w| %.3f' % np.abs(Wn).max(), 'biases(target units):', bn[red[:,1]])
