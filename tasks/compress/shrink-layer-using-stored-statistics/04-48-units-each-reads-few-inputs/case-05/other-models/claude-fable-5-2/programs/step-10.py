# WHY: analyse EXECUTE results of passes 1-2 (source vs candidate outputs on inputs drawn from the recovered law): empirical relative squared error, compared with the analytic prediction. Only EXECUTE outputs are analysed; no network is run here.
import numpy as np, glob
np.set_printoptions(precision=4, suppress=True, linewidth=200)
g2 = np.asarray(W['g2']); gate = float(W['gate'][0])
law = np.load('/work/law.npz')
Ys, Yc, Hs, Hc = [], [], [], []
for k in (1,2):
    z = np.load('/work/pass_%d.npz'%k)
    Ys.append(z['source__outputs']); Yc.append(z['answer__outputs']); Hs.append(z['source__hidden']); Hc.append(z['answer__hidden'])
Ys, Yc, Hs, Hc = map(np.concatenate, (Ys, Yc, Hs, Hc))
print('n =', len(Ys), ' hidden identical between source and candidate:', np.max(np.abs(Hs-Hc)))
num = np.sum((Yc-Ys)**2)
den_s = np.sum((Ys-Ys.mean(0))**2)
den_p = len(Ys)*np.sum(g2**2)
print('per-sample squared error:', np.sum((Yc-Ys)**2,axis=1))
print('per-sample ||y - E y||^2 / sum g2^2 (source):', np.sum((Ys-np.asarray(W['be2']))**2,axis=1)/np.sum(g2**2))
print('relative error (sample-mean denominator):', num/den_s, '  (population denominator):', num/den_p, '  predicted 0.0365, gate', gate)
