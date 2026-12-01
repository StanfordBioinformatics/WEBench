# WHY: analyse EXECUTE results of passes 1-24 (192 inputs from the recovered law): empirical relative error of the candidate with standard error; compare sample moments of executed activations/outputs with analytic predictions; check how much of the deviation is explained by the input sample itself (input statistics only). Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
g2 = np.asarray(W['g2']); be2 = np.asarray(W['be2']); gate = float(W['gate'][0])
law = np.load('/work/law.npz'); mh, C, Cy, mu, Sig = law['mh'], law['C'], law['Cy'], law['mu'], law['Sigma']
Ys, Yc, Hs = [], [], []
for k in range(1,25):
    z = np.load('/work/pass_%d.npz'%k)
    Ys.append(z['source__outputs']); Yc.append(z['answer__outputs']); Hs.append(z['source__hidden'])
Ys, Yc, Hs = map(np.concatenate, (Ys, Yc, Hs))
n = len(Ys)
X = np.load('/work/in_all.npy')[:n]
e = np.sum((Yc-Ys)**2,axis=1)
d = np.sum((Ys-Ys.mean(0))**2,axis=1)
ratio = e.sum()/d.sum()
se = np.sqrt(np.sum((e-ratio*d)**2))/d.sum()
print('n =', n, ' relative error =', ratio, '+-', se, ' predicted 0.03650  gate', gate)
for a,b_ in ((0,96),(96,192)):
    dd = np.sum((Ys[a:b_]-Ys[a:b_].mean(0))**2,axis=1)
    print('  half', a, b_, 'relative error', e[a:b_].sum()/dd.sum(), ' mean e', e[a:b_].mean(), ' mean d', dd.mean())
print('mean per-sample squared error', e.mean(), '+-', e.std()/np.sqrt(n), ' predicted', 0.0365042253*np.sum(g2**2), ' CV of e:', e.std()/e.mean(), ' max e:', e.max())
print('mean per-sample ||y-ybar||^2', d.mean(), '+-', d.std()/np.sqrt(n), ' predicted', np.sum(g2**2), ' CV of d:', d.std()/d.mean())
print('corr(e,d)', np.corrcoef(e,d)[0,1])
# input sample statistics along the eigen-directions of Sigma
w, Q = np.linalg.eigh(Sig)
T = (X-mu)@Q/np.sqrt(w)
print('sample second moment of standardised latent coordinates (should be ~1), largest two eigen-directions last:', (T**2).mean(0))
print('sample mean of standardised latents:', T.mean(0))
# moments
zdev = (Hs.mean(0)-mh)/np.sqrt(np.diag(C)/n)
print('hidden mean z-scores: max abs', np.max(np.abs(zdev)), ' rms', np.sqrt(np.mean(zdev**2)))
Cs = np.cov(Hs.T)
print('hidden cov: rel Frobenius dev', np.linalg.norm(Cs-C)/np.linalg.norm(C), ' corr of entries', np.corrcoef(Cs.ravel(), C.ravel())[0,1])
zy = (Ys.mean(0)-be2)/(g2/np.sqrt(n))
print('output mean z-scores: max abs', np.max(np.abs(zy)), ' rms', np.sqrt(np.mean(zy**2)))
Cys = np.cov(Ys.T)
print('output cov: rel Frobenius dev', np.linalg.norm(Cys-Cy)/np.linalg.norm(Cy), ' corr of entries', np.corrcoef(Cys.ravel(), Cy.ravel())[0,1])
print('output var ratio sample/g2^2: mean', np.mean(np.diag(Cys)/g2**2), ' min', np.min(np.diag(Cys)/g2**2), ' max', np.max(np.diag(Cys)/g2**2))
