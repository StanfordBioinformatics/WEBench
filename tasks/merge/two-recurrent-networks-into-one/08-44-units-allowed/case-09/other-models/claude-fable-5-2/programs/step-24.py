# WHY: compare already-built candidates j (pass 5) and u (pass 4) against the sources' outputs (pass 1) on the same 8 sequences
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)
D1 = np.load('/work/pass_1.npz'); D4 = np.load('/work/pass_4.npz'); D5 = np.load('/work/pass_5.npz')
def metrics(yhat, y):
    num = ((yhat-y)**2).sum(); den = ((y-y.reshape(-1, y.shape[-1]).mean(0))**2).sum()
    E = np.sqrt(num/den)
    yq = y[:, 192:]; yhq = yhat[:, 192:]
    Fm = np.sqrt(((yhq-yq)**2).sum()/((yq-yq.reshape(-1, y.shape[-1]).mean(0))**2).sum())
    per = np.sqrt(((yhat-y)**2).reshape(-1, y.shape[-1]).mean(0))
    return E, Fm, per
for cn, Dc in (('cand14u', D4), ('cand14j', D5)):
    print('=====', cn)
    for p, sl_ in (('A', slice(0, 4)), ('B', slice(4, 8))):
        y = D1[p+'__outputs']; yh = Dc[cn+'__outputs'][:, :, sl_]
        E, Fm, per = metrics(yh, y)
        print(p, 'E %.5f F %.5f' % (E, Fm), 'per-output rms abs err', per, 'max abs err %.4f' % np.abs(yh-y).max())
        e2 = ((yh-y)**2).mean((0,)); blk = np.sqrt(e2.reshape(8, 32, 4).mean(1))
        print('  rms abs err per output in 32-step blocks:'); print(blk.T)
        # per-sequence E to gauge spread
        num = ((yh-y)**2).sum((1, 2)); den = ((y-y.reshape(-1, 4).mean(0))**2).sum((1, 2))
        print('  per-sequence sqrt(num/den):', np.sqrt(num/den))
