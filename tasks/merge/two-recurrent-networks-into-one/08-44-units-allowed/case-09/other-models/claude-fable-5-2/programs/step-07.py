# WHY: analyse the measured activations of A and B (pass 1): output variances, linear vs nonlinear contributions, small-signal check of linear units, size of the linear readouts into the gates, gate sensitivities
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
H = 64
D = np.load('/work/pass_1.npz')
S = {p: dict(np.load('/work/lin_'+p+'.npz')) for p in 'AB'}
for p in 'AB':
    y = D[p+'__outputs']; h = D[p+'__state']; z = D[p+'__update_gate']; r = D[p+'__reset_gate']; n = D[p+'__new_gate']
    N = S[p]['N']; L = S[p]['L']; V = W[p+'_V']; c = W[p+'_c']; Whh = W[p+'_W_hh']; bhh = W[p+'_b_hh']
    print('=====', p)
    print('output mean', y.reshape(-1, 4).mean(0), 'var', y.reshape(-1, 4).var(0), 'var last quarter', y[:, 192:].reshape(-1, 4).var(0))
    yl = h[:, :, L]@V[:, L].T; yn = h[:, :, N]@V[:, N].T
    print('linear part var', yl.reshape(-1, 4).var(0), 'nonlinear part var', yn.reshape(-1, 4).var(0))
    print('recon err', np.abs(yl+yn+c-y).max())
    print('linear units |h| max', np.abs(h[:, :, L]).max(), 'rms', np.sqrt((h[:, :, L]**2).mean()), ' z std over time (max over units)', z[:, :, L].std((0, 1)).max(), 'r std', r[:, :, L].std((0, 1)).max())
    print('n-vs-h check, linear units: max |n| ', np.abs(n[:, :, L]).max())
    # readouts of linear state into nonlinear gates: contribution P s_{t-1}
    hprev = np.concatenate([np.zeros_like(h[:, :1]), h[:, :-1]], axis=1)
    for g, gn in enumerate('rzn'):
        Wg = Whh[g*H:(g+1)*H]
        lin = hprev[:, :, L]@Wg[np.ix_(N, L)].T; non = hprev[:, :, N]@Wg[np.ix_(N, N)].T
        print('gate', gn, 'linear-readout std per N unit', lin.reshape(-1, len(N)).std(0))
        print('gate', gn, 'N-N recurrent  std per N unit', non.reshape(-1, len(N)).std(0))
    zz = z[:, :, N]; rr = r[:, :, N]; nn = n[:, :, N]; hp = hprev[:, :, N]
    print('N units: mean z', zz.reshape(-1, len(N)).mean(0)); print('N units: std z', zz.reshape(-1, len(N)).std(0))
    print('N units: mean r', rr.reshape(-1, len(N)).mean(0)); print('N units: std r', rr.reshape(-1, len(N)).std(0))
    print('N units: std h', h[:, :, N].reshape(-1, len(N)).std(0)); print('N units: max|h|', np.abs(h[:, :, N]).reshape(-1, len(N)).max(0))
    inner = hprev@Whh[2*H:][N].T + bhh[2*H+N]
    sz = zz*(1-zz)*(hp-nn); sr = (1-zz)*(1-nn**2)*inner*rr*(1-rr); sn = (1-zz)*(1-nn**2)*rr
    print('rms sensitivity dh/dpre_z', np.sqrt((sz**2).reshape(-1, len(N)).mean(0)))
    print('rms sensitivity dh/dpre_r', np.sqrt((sr**2).reshape(-1, len(N)).mean(0)))
    print('rms sensitivity dh/dinner_n', np.sqrt((sn**2).reshape(-1, len(N)).mean(0)))
    print('cov of outputs'); print(np.cov(y.reshape(-1, 4).T))
