# WHY: compare the exact 16-state single-source candidates (pass 2) with the sources' outputs (pass 1) on the same inputs, to validate the embedding design
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)
D1 = np.load('/work/pass_1.npz'); D2 = np.load('/work/pass_2.npz')
def metrics(yhat, y):
    num = ((yhat-y)**2).sum(); den = ((y-y.reshape(-1, y.shape[-1]).mean(0))**2).sum()
    E = np.sqrt(num/den)
    yq = y[:, 192:]; yhq = yhat[:, 192:]
    Fm = np.sqrt(((yhq-yq)**2).sum()/((yq-yq.reshape(-1, y.shape[-1]).mean(0))**2).sum())
    per = np.sqrt(((yhat-y)**2).reshape(-1, y.shape[-1]).mean(0)/y.reshape(-1, y.shape[-1]).var(0))
    return E, Fm, per
for p, sl_ in (('A', slice(0, 4)), ('B', slice(4, 8))):
    y = D1[p+'__outputs']; yh = D2['cand'+p+'16__outputs'][:, :, sl_]
    E, Fm, per = metrics(yh, y)
    print(p, 'E', E, 'F', Fm, 'per-output rel err', per, 'max abs err', np.abs(yh-y).max())
    st = D2['cand'+p+'16__state']
    print('  linear-unit state rms', np.sqrt((st[:, :, -30:]**2).mean((0, 1))))
    print('  other outputs max abs', np.abs(np.delete(D2['cand'+p+'16__outputs'], np.arange(8)[sl_], axis=2)).max())
