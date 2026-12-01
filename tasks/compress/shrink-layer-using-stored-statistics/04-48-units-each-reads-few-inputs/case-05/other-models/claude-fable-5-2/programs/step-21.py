# WHY: analyse EXECUTE results of passes 1-12 (96 inputs from the recovered law): empirical relative error of the candidate with a rough standard error, and comparison of sample moments of executed hidden activations / outputs with the analytic population moments. Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
g2 = np.asarray(W['g2']); be2 = np.asarray(W['be2']); gate = float(W['gate'][0])
law = np.load('/work/law.npz'); mh, C, Cy = law['mh'], law['C'], law['Cy']
Ys, Yc, Hs = [], [], []
for k in range(1,13):
    z = np.load('/work/pass_%d.npz'%k)
    Ys.append(z['source__outputs']); Yc.append(z['answer__outputs']); Hs.append(z['source__hidden'])
Ys, Yc, Hs = map(np.concatenate, (Ys, Yc, Hs))
n = len(Ys)
e = np.sum((Yc-Ys)**2,axis=1)
d = np.sum((Ys-Ys.mean(0))**2,axis=1)
ratio = e.sum()/d.sum()
# delta-method standard error of the ratio
se = np.sqrt(np.sum((e-ratio*d)**2))/d.sum()
print('n =', n, ' relative error =', ratio, '+-', se, ' predicted 0.03650  gate', gate)
print('mean per-sample squared error', e.mean(), ' predicted', 0.0365042*np.sum(g2**2), ' CV of e:', e.std()/e.mean(), ' max e:', e.max())
print('mean per-sample ||y-ybar||^2', d.mean(), ' predicted', np.sum(g2**2), ' CV of d:', d.std()/d.mean())
# moments of executed hidden activations vs analytic
print('hidden mean: max abs dev', np.max(np.abs(Hs.mean(0)-mh)), ' typical se', np.sqrt(np.diag(C)/n).mean())
Cs = np.cov(Hs.T)
print('hidden cov: rel Frobenius dev', np.linalg.norm(Cs-C)/np.linalg.norm(C), ' corr of entries', np.corrcoef(Cs.ravel(), C.ravel())[0,1])
print('output mean vs be2: max abs dev', np.max(np.abs(Ys.mean(0)-be2)), ' typical se', (g2/np.sqrt(n)).mean())
Cys = np.cov(Ys.T)
print('output cov: rel Frobenius dev', np.linalg.norm(Cys-Cy)/np.linalg.norm(Cy), ' corr of entries', np.corrcoef(Cys.ravel(), Cy.ravel())[0,1])
print('output var ratio sample/g2^2: mean', np.mean(np.diag(Cys)/g2**2), ' min', np.min(np.diag(Cys)/g2**2), ' max', np.max(np.diag(Cys)/g2**2))
