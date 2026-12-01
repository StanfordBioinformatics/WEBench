# WHY: numeric comparison of the EXECUTE results so far (agreement, logit error, noise vs deterministic parts) to decide the next pre-stated candidates
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
src = out(1)
runs = {'tone_reg(src)': out(2), 'tone_tan(src)': out(3), 'L1 cam': out(4), 'N0 cam': out(5), 'L1 cam nonoise': out(7), 'W10 cam': out(8), 'A10 cam': out(9)}
srt = np.sort(src,1); margin = srt[:,-1]-srt[:,-2]; top = src.argmax(1)
def cen(d): return d - d.mean(1, keepdims=True)
print("%-16s agree  rmsErr  rmsCentred  meanTopDrop  worstClassShift  marginRetained(#>0)" % "run")
for nm, o in runs.items():
    d = o - src; ag = (o.argmax(1) == top)
    # candidate margin of the source's top class
    oc = o.copy(); t = oc[np.arange(16), top]; oc[np.arange(16), top] = -1e9; cm = t - oc.max(1)
    print("%-16s %2d/16  %.3f   %.3f      %+.3f        %+.3f (class %d)   median cand-margin %+.3f, min %+.3f" % (nm, ag.sum(), np.sqrt((d**2).mean()), np.sqrt((cen(d)**2).mean()), (cm - margin).mean(), d.mean(0)[np.abs(d.mean(0)).argmax()], np.abs(d.mean(0)).argmax(), np.median(cm), cm.min()))
print("noise effect on L1: rms (L1 cam - L1 nonoise) = %.3f" % np.sqrt(((out(4)-out(7))**2).mean()))
print("per-image rms centred error:")
for nm, o in runs.items():
    print("  %-16s" % nm, np.sqrt((cen(o-src)**2).mean(1)))
print("source margins     ", margin)
for a, b in [('A10 cam','W10 cam'), ('A10 cam','tone_reg(src)'), ('W10 cam','tone_reg(src)'), ('A10 cam', 'L1 cam')]:
    print("corr of centred errors %s vs %s: %.3f" % (a, b, np.corrcoef(cen(runs[a]-src).ravel(), cen(runs[b]-src).ravel())[0,1]))
print("mean class shift A10:", (runs['A10 cam']-src).mean(0)); print("mean class shift W10:", (runs['W10 cam']-src).mean(0))
