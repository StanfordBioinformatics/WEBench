# WHY: fix the builder's state scaling (whiten by second moment incl. the bias-driven offset, sigma_h=1e-4) so the linear units stay in the small-signal regime; rebuild the exact 16-state single-source test candidates
import numpy as np, sys, re
src = open('/work/builder.py').read()
old = "    w, U = np.linalg.eigh(Sigq); M = sigma_h*(U/np.sqrt(w))@U.T; Minv = np.linalg.inv(M)\n"
new = ("    qstar = np.linalg.solve(np.eye(k)-Fr, gr)\n"
       "    w, U = np.linalg.eigh(Sigq + np.outer(qstar, qstar)); M = sigma_h*(U/np.sqrt(w))@U.T; Minv = np.linalg.inv(M)\n")
assert old in src
src = src.replace(old, new).replace("sigma_h=1e-3", "sigma_h=1e-4")
open('/work/builder.py', 'w').write(src)
sys.path.insert(0, '/work')
import builder as B
J = np.load('/work/joint16.npz'); F, G, C = J['Fr'], J['Gr'], J['Cr']
qs = np.linalg.solve(np.eye(16)-F, G[:, 8])
Sig = B.colored_cov(F, G[:, :8], B.input_groups())
w, U = np.linalg.eigh(Sig); 
print('offset in fluctuation-whitened coords (|.| sorted):', np.sort(np.abs((U/np.sqrt(w)).T@qs))[::-1])
print('readout offsets C s*: max abs', np.abs(C@qs).max(), ' rms', np.sqrt(((C@qs)**2).mean()))
for p in 'AB':
    net = B.build(W, [p], F, G[:, :8], G[:, 8], C, np.zeros(C.shape[0]))
    np.savez('/work/cand'+p+'16.npz', **net)
    print(p, {k: (v.shape, float(np.abs(v).max())) for k, v in net.items()})
