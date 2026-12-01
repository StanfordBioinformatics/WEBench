# WHY: numeric comparison of EXECUTE results including U and Ud
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
src = out(1); top = src.argmax(1)
runs = {'Tc tone-cond': out(11), 'L1 cam': out(4), 'A10 cam': out(9), 'A30 cam': out(10), 'U cam': out(12), 'Ud cam': out(13)}
def cen(d): return d - d.mean(1, keepdims=True)
for nm, o in runs.items():
    d = o - src; ag = (o.argmax(1) == top)
    oc = o.copy(); t = oc[np.arange(16), top]; oc[np.arange(16), top] = -1e9; cm = t - oc.max(1)
    print("%-13s agree %2d/16 rmsCentred %.3f  median cand-margin %+.3f min %+.3f  class shift %s" % (nm, ag.sum(), np.sqrt((cen(d)**2).mean()), np.median(cm), cm.min(), d.mean(0)))
print("per-image rms centred error:")
for nm, o in runs.items(): print("  %-13s" % nm, np.sqrt((cen(o-src)**2).mean(1)))
for a, b in [('Ud cam','A30 cam'), ('Ud cam','Tc tone-cond'), ('Ud cam','U cam'), ('U cam', 'L1 cam')]:
    print("corr %s vs %s: %.3f" % (a, b, np.corrcoef(cen(runs[a]-src).ravel(), cen(runs[b]-src).ravel())[0,1]))
r = cen(runs['Ud cam']-src) - cen(runs['Tc tone-cond']-src); print("rms of (Ud err - Tc err): %.3f" % np.sqrt((r**2).mean()))
# direction of the delta effect in logit space (Ud - U) vs remaining error of Ud
dd = cen(runs['Ud cam'] - runs['U cam']); eU = cen(runs['U cam']-src); eUd = cen(runs['Ud cam']-src)
print("projection of U error on the (Ud-U) direction: slope %.3f (1.0 = delta removed exactly the right amount; <1 means overshoot)" % (-(dd*eU).sum()/(dd*dd).sum()))
