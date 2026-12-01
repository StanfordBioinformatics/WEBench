# WHY: numeric comparison of the stated design family on images 0-15 (EXECUTE results), to choose which members to validate further
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
def cen(d): return d - d.mean(1, keepdims=True)
src = out(1); top = src.argmax(1)
runs = {'M1d': 23, 'M2d': 24, 'M4d': 14, 'M16d': 15, 'A30': 10, 'Ud': 13, 'U2d': 16}
E = {}
for nm, i in runs.items():
    o = out(i); d = o - src; E[nm] = cen(d)
    oc = o.copy(); t = oc[np.arange(16), top]; oc[np.arange(16), top] = -1e9; cm = t - oc.max(1)
    a = (cen(o)*cen(src)).sum(1)/(cen(src)**2).sum(1)
    print("%-5s agree %2d/16 rmsCentred %.3f cand-margin median %+.3f min %+.3f #neg %d  slope %.3f  class shift %s" % (nm, (o.argmax(1)==top).sum(), np.sqrt((cen(d)**2).mean()), np.median(cm), cm.min(), (cm<0).sum(), a.mean(), d.mean(0)))
print("per-image rms:")
for nm in runs: print("  %-5s" % nm, np.sqrt((E[nm]**2).mean(1)))
print("error correlations: M1d-M4d %.3f  M1d-U2d %.3f  M2d-U2d %.3f M4d-U2d %.3f" % (np.corrcoef(E['M1d'].ravel(), E['M4d'].ravel())[0,1], np.corrcoef(E['M1d'].ravel(), E['U2d'].ravel())[0,1], np.corrcoef(E['M2d'].ravel(), E['U2d'].ravel())[0,1], np.corrcoef(E['M4d'].ravel(), E['U2d'].ravel())[0,1]))
# how the source's top-class margin moves along the family (analysis only)
for nm, i in runs.items():
    o = out(i); oc = o.copy(); t = oc[np.arange(16), top]; oc[np.arange(16), top] = -1e9
    print("  %-5s cand margins of source top class:" % nm, t - oc.max(1))
