# WHY: build candidate K7 = elementwise max minus a flat scale-tracking offset that removes half of the mean slack (measured mean fc1 activation on probes), so its average level equals K2 while keeping the full unit-specific term
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=220)
Hh = np.concatenate([np.load(f'/work/pass_{i}.npz')['source__fc1'] for i in range(1,7)])
m = Hh.mean(0); Lbar = Hh.sum(1).mean()
fc2_w = np.array(W['fc2_w'], dtype=np.float64); fc2_b = np.array(W['fc2_b'], dtype=np.float64); red = np.array(W['redirect']).astype(int)
def build_K7(delta=0.0):
    Wn = np.zeros((20,128)); bn = np.zeros(20); cs=[]
    for p,(s,t) in enumerate(red):
        ad = np.abs(fc2_w[s]-fc2_w[t])
        c = 0.5*(ad@m)/Lbar
        row = (1+delta)*fc2_w[t] + (1-delta)*fc2_w[s] + ad - c
        b = (1+delta)*fc2_b[t] + (1-delta)*fc2_b[s] + abs(fc2_b[s]-fc2_b[t])
        Wn[t]=row; bn[t]=b; Wn[s]=row; bn[s]=b-1000.0; cs.append(c)
    return Wn,bn,np.array(cs)
Wn,bn,cs = build_K7(0.0)
np.savez('/work/cand_K7.npz', new_fc2_w=Wn, new_fc2_b=bn)
print('mean L1 %.2f; flat offsets c_p per pair:' % Lbar, cs)
print('K7 saved; max|w| %.3f' % np.abs(Wn).max())
