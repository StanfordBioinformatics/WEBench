# WHY: build full-camera candidates = border-aware band-equalised PSE design (two convergence levels) + per-unit conditional gamma linearisation; print analytic per-unit band-power spread (weights + camera equations + prior only)
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L, camlib3 as L3
np.set_printoptions(precision=3, suppress=True, linewidth=230)
s = open('/work/camlib3.py').read()
if 'centers=None, verbose' not in s:
    s = s.replace("def vdesign2(prior, Mo, mode='pse', boost=4.0, band_eq=0, damp=0.5, verbose=False):",
                  "def vdesign2(prior, Mo, mode='pse', boost=4.0, band_eq=0, damp=0.5, centers=None, verbose=False):")
    s = s.replace("    gains = np.ones(4)\n    for it in range(band_eq + 1):\n        Q = pse_Q2(prior, Mo, mode=mode, gains=(None if band_eq == 0 else gains))",
                  "    centers = (0.4, 1.2, 2.0, 2.8) if centers is None else centers\n    edges = [0.0] + [0.5*(centers[i]+centers[i+1]) for i in range(len(centers)-1)] + [5.0]\n    gains = np.ones(len(centers))\n    for it in range(band_eq + 1):\n        Q = pse_Q2(prior, Mo, mode=mode, gains=(None if band_eq == 0 else gains), centers=centers)")
    s = s.replace("        be = band_energy(prior, Mo, Kt)\n        ratio = np.array([float(x[1].sum()/x[0].sum()) for x in be])",
                  "        be = band_energy(prior, Mo, Kt, edges=edges)\n        ratio = np.array([float(x[1].sum()/x[0].sum()) for x in be])")
    open('/work/camlib3.py', 'w').write(s)
import importlib; importlib.reload(L3)
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
Mf = L3.model(pr, 'full')
print("== A: 4 bands, 6 iterations (as t3)"); DA = L3.vdesign2(pr, Mf, 'pse', boost=4.0, band_eq=6, verbose=False); print("   gains", DA['gains'], "ratio", DA['ratio'])
print("== B: 4 bands, 16 iterations"); DB = L3.vdesign2(pr, Mf, 'pse', boost=4.0, band_eq=16, verbose=False); print("   gains", DB['gains'], "ratio", DB['ratio'])
for nm, D in (('A', DA), ('B', DB)):
    be = L3.band_energy(pr, Mf, D['Kt'])
    r1 = be[1][1]/be[1][0]; r2 = be[2][1]/be[2][0]; r0 = be[0][1]/be[0][0]
    print(nm, "per-unit band ratio: band0 [%.2f..%.2f], band1 [%.2f..%.2f] sd %.2f, band2 [%.2f..%.2f] sd %.2f" % (r0.min(), r0.max(), r1.min(), r1.max(), r1.std(), r2.min(), r2.max(), r2.std()),
          " noise sd mean %.3f, max %.3f" % (np.sqrt(L3.var_(D['Kt'], Mf['Dn'])).mean(), np.sqrt(L3.var_(D['Kt'], Mf['Dn'])).max()), " a_ac mean %.3f" % D['a_ac'].mean())
    print("   border report:", {k: (round(v[0], 3), round(v[1], 3)) for k, v in L3.border_report(Mf, D['Kt']).items()})
    al, be_ = L3.linearize(Mf, D, cond=True); Kp, bp = L3.assemble(Mf, D, al, be_)
    L.save_candidate('/work/f_%s_cond.npz' % nm, Kp, bp)
    print("   saved f_%s_cond: |Kp| mean %.2f max %.2f, bias" % (nm, np.linalg.norm(Kp, axis=1).mean(), np.linalg.norm(Kp, axis=1).max()), bp)
    np.save('/work/Kt_%s.npy' % nm, D['Kt'])
