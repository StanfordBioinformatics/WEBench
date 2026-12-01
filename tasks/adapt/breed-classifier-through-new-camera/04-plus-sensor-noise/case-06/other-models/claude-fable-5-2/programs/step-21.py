# WHY: numeric comparison of EXECUTE results (passes 1-11) to quantify what the conditional linearisation and lambda change achieved
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
src = out(1); top = src.argmax(1)
runs = {'tone_reg(src)': out(2), 'Tc tone-cond': out(11), 'L1 cam': out(4), 'L1 nonoise': out(7), 'W10 cam': out(8), 'A10 cam': out(9), 'A30 cam': out(10)}
def cen(d): return d - d.mean(1, keepdims=True)
for nm, o in runs.items():
    d = o - src; ag = (o.argmax(1) == top)
    oc = o.copy(); t = oc[np.arange(16), top]; oc[np.arange(16), top] = -1e9; cm = t - oc.max(1)
    print("%-14s agree %2d/16 rmsCentred %.3f  median cand-margin %+.3f  mean class shift %s" % (nm, ag.sum(), np.sqrt((cen(d)**2).mean()), np.median(cm), d.mean(0)))
print("per-image rms centred error:")
for nm, o in runs.items(): print("  %-14s" % nm, np.sqrt((cen(o-src)**2).mean(1)))
for a, b in [('A30 cam','A10 cam'), ('A30 cam','Tc tone-cond'), ('A10 cam','Tc tone-cond'), ('A30 cam','L1 cam')]:
    print("corr %s vs %s: %.3f" % (a, b, np.corrcoef(cen(runs[a]-src).ravel(), cen(runs[b]-src).ravel())[0,1]))
# residual of A30 after removing the tone-only part
r = cen(runs['A30 cam']-src) - cen(runs['Tc tone-cond']-src); print("rms of (A30 err - Tc err): %.3f" % np.sqrt((r**2).mean()))
r = cen(runs['A10 cam']-src) - cen(runs['Tc tone-cond']-src); print("rms of (A10 err - Tc err): %.3f" % np.sqrt((r**2).mean()))
