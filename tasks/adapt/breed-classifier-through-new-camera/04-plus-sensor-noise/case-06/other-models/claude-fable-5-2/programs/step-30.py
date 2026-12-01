# WHY: numeric comparison of screening results (passes 10-16) to pick the designs worth validating on fresh synthetic photographs
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
src = out(1); top = src.argmax(1)
runs = {'Tc tone-cond': out(11), 'A30': out(10), 'Ud': out(13), 'M4d': out(14), 'M16d': out(15), 'U2d': out(16)}
def cen(d): return d - d.mean(1, keepdims=True)
for nm, o in runs.items():
    d = o - src; ag = (o.argmax(1) == top)
    oc = o.copy(); t = oc[np.arange(16), top]; oc[np.arange(16), top] = -1e9; cm = t - oc.max(1)
    print("%-13s agree %2d/16 rmsCentred %.3f  cand-margin median %+.3f min %+.3f #neg %d  class shift %s" % (nm, ag.sum(), np.sqrt((cen(d)**2).mean()), np.median(cm), cm.min(), (cm<0).sum(), d.mean(0)))
print("per-image rms centred error:")
for nm, o in runs.items(): print("  %-13s" % nm, np.sqrt((cen(o-src)**2).mean(1)))
print("corr U2d vs Ud %.3f, U2d vs M4d %.3f, U2d vs Tc %.3f" % tuple(np.corrcoef(cen(runs['U2d']-src).ravel(), cen(runs[b]-src).ravel())[0,1] for b in ('Ud','M4d','Tc tone-cond')))
avg = 0.5*(runs['U2d'] + runs['M4d']); d = avg - src
print("(hypothetical average of U2d and M4d logits, analysis only) rms %.3f agree %d" % (np.sqrt((cen(d)**2).mean()), (avg.argmax(1)==top).sum()))
r = cen(runs['U2d']-src) - cen(runs['Tc tone-cond']-src); print("rms of (U2d err - Tc err): %.3f" % np.sqrt((r**2).mean()))
