# WHY: compare the rescaled exact 16-state single-source candidates (pass 3) with the sources' outputs (pass 1) on the same inputs
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=250)
D1 = np.load('/work/pass_1.npz'); D2 = np.load('/work/pass_3.npz')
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
    print('  state rms per unit', np.sqrt((st**2).mean((0, 1)))[:34])
    err_t = np.sqrt(((yh-y)**2).mean((0, 2)))
    print('  rms err by time block of 32 steps', np.sqrt((err_t**2).reshape(8, 32).mean(1)))
