# WHY: derive readout-row importance weights from a stated first-order mechanism (delta_h = sensitivity * delta_preactivation, delta_y = V delta_h), using summary statistics of the SOURCE activations measured in pass 1
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
H = 64
D = np.load('/work/pass_1.npz')
S = {p: dict(np.load('/work/lin_'+p+'.npz')) for p in 'AB'}
kappa = 2.0   # safety factor (variance) for un-modelled recurrent propagation between gated units
wrows = []; info = {}
for p in 'AB':
    y = D[p+'__outputs']; h = D[p+'__state']; z = D[p+'__update_gate']; r = D[p+'__reset_gate']; n = D[p+'__new_gate']
    N = S[p]['N']; V = W[p+'_V']; Whh = W[p+'_W_hh']; bhh = W[p+'_b_hh']; nn_ = len(N)
    hprev = np.concatenate([np.zeros_like(h[:, :1]), h[:, :-1]], axis=1)
    zz = z[:, :, N].reshape(-1, nn_); rr = r[:, :, N].reshape(-1, nn_); nn = n[:, :, N].reshape(-1, nn_); hp = hprev[:, :, N].reshape(-1, nn_)
    inner = (hprev@Whh[2*H:][N].T + bhh[2*H+N]).reshape(-1, nn_)
    a_n = np.sqrt((((1-nn**2)*rr)**2).mean(0))                         # quasi-static gain: inner-n preactivation -> h
    a_r = np.sqrt((((1-nn**2)*inner*rr*(1-rr))**2).mean(0))            # quasi-static gain: r preactivation -> h
    a_z = np.sqrt(((zz*(1-zz)*(hp-nn))**2).mean(0))/np.sqrt(1-zz.mean(0)**2)   # per-step injection, incoherent accumulation
    Vn = np.linalg.norm(V[:, N], axis=0)
    Dp = y.reshape(-1, 4).var(0).sum()
    wg = kappa*np.vstack([a_r, a_z, a_n])**2*Vn**2/Dp                   # rows r, z, n  (same order as the readout matrix P)
    wv = np.ones(4)/Dp
    print('=====', p, 'D_p (sum of output variances) %.3f' % Dp)
    print('a_r', a_r); print('a_z', a_z); print('a_n', a_n); print('|V col|', Vn)
    print('row weights r', wg[0]); print('row weights z', wg[1]); print('row weights n', wg[2]); print('row weights V', wv)
    wrows += [wg.reshape(-1), wv]
wrow = np.concatenate(wrows)
print('total rows', wrow.shape, 'min', wrow.min(), 'max', wrow.max())
np.save('/work/wrow_sens.npy', wrow)
