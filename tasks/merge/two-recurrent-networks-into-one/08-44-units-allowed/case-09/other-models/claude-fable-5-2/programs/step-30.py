# WHY: evaluate the answer candidate on 16 fresh sequences (passes 6-8) plus the earlier 8, with the grader's ratio estimator and a delta-method 95% upper bound
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)
D1 = np.load('/work/pass_1.npz'); D5 = np.load('/work/pass_5.npz'); D6 = np.load('/work/pass_6.npz'); D7 = np.load('/work/pass_7.npz'); D8 = np.load('/work/pass_8.npz')
def gate_stats(yh, y, t0=0):
    y = y[:, t0:]; yh = yh[:, t0:]
    ybar = y.reshape(-1, y.shape[-1]).mean(0)
    num = ((yh-y)**2).sum((1, 2)); den = ((y-ybar)**2).sum((1, 2)); n = len(num)
    R = num.sum()/den.sum()
    # delta method for ratio of means
    nb, db = num.mean(), den.mean()
    var = (np.var(num, ddof=1) - 2*R*np.cov(num, den, ddof=1)[0, 1] + R**2*np.var(den, ddof=1))/(n*db**2)
    up = R + 1.96*np.sqrt(max(var, 0))
    return np.sqrt(R), np.sqrt(up)
sets = {'fresh16': (np.concatenate([D6['A__outputs'], D7['A__outputs']]), np.concatenate([D6['B__outputs'], D7['B__outputs']]), D8['answer__outputs']),
        'first8': (D1['A__outputs'], D1['B__outputs'], D5['cand14j__outputs'])}
sets['all24'] = tuple(np.concatenate([sets['fresh16'][i], sets['first8'][i]]) for i in range(3))
for nm, (yA, yB, yh) in sets.items():
    EA = gate_stats(yh[:, :, :4], yA); FA = gate_stats(yh[:, :, :4], yA, 192); EB = gate_stats(yh[:, :, 4:], yB); FB = gate_stats(yh[:, :, 4:], yB, 192)
    print('%-8s E_A %.5f (95%% up %.5f)  F_A %.5f (up %.5f)  E_B %.5f (up %.5f)  F_B %.5f (up %.5f)' % (nm, *EA, *FA, *EB, *FB))
yA, yB, yh = sets['all24']
print('per-output rms abs err A', np.sqrt(((yh[:, :, :4]-yA)**2).mean((0, 1))), 'B', np.sqrt(((yh[:, :, 4:]-yB)**2).mean((0, 1))))
print('per-output var A', yA.reshape(-1, 4).var(0), 'B', yB.reshape(-1, 4).var(0))
print('max abs err A %.4f B %.4f' % (np.abs(yh[:, :, :4]-yA).max(), np.abs(yh[:, :, 4:]-yB).max()))
print('finite:', bool(np.isfinite(yh).all()))
