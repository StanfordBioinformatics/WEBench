# WHY: compare the two already-built 44-unit candidates (pass 4) against the sources' outputs (pass 1) on the same 8 sequences: E, F, per-output and per-time-block errors
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)
D1 = np.load('/work/pass_1.npz'); D4 = np.load('/work/pass_4.npz')
def metrics(yhat, y):
    num = ((yhat-y)**2).sum(); den = ((y-y.reshape(-1, y.shape[-1]).mean(0))**2).sum()
    E = np.sqrt(num/den)
    yq = y[:, 192:]; yhq = yhat[:, 192:]
    Fm = np.sqrt(((yhq-yq)**2).sum()/((yq-yq.reshape(-1, y.shape[-1]).mean(0))**2).sum())
    per = np.sqrt(((yhat-y)**2).reshape(-1, y.shape[-1]).mean(0)/y.reshape(-1, y.shape[-1]).var(0))
    return E, Fm, per
for cn in ('cand14u', 'cand14x'):
    print('=====', cn)
    for p, sl_ in (('A', slice(0, 4)), ('B', slice(4, 8))):
        y = D1[p+'__outputs']; yh = D4[cn+'__outputs'][:, :, sl_]
        E, Fm, per = metrics(yh, y)
        print(p, 'E %.5f F %.5f' % (E, Fm), 'per-output rel err', per, 'max abs err %.4f' % np.abs(yh-y).max())
        e2 = ((yh-y)**2).mean((0,))            # [T,4]
        blk = np.sqrt(e2.reshape(16, 16, 4).mean(1))
        print('  rms abs err per output in 16-step blocks:'); print(blk.T)
