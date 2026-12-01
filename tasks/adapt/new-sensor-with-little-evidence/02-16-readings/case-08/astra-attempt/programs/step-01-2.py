# WHY: Inspect supplied weights and sensor statistics to guide analytic calibration.
import numpy as np
print(type(W), list(W.keys()))
np.savez('/work/source_arrays.npz', **{k: np.array(v) for k, v in W.items()})
P = np.array(W['P'])
Q = np.linalg.inv(P)
C = Q @ Q.T
X = np.array(W['deploy_x'])
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, bias=True)
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print('planes', W['planes'])
print('source mu', W['mu'])
print('source C', C)
print('C eigenvalues', np.linalg.eigvalsh(C))
print('deploy mean', m)
print('deploy covariance', S)
print('deploy covariance eigenvalues', np.linalg.eigvalsh(S))
for k in ['W1','b1','W2','b2','W3','b3']:
    a=np.array(W[k])
    print(k, 'min/max', a.min(), a.max(), 'norm', np.linalg.norm(a))
