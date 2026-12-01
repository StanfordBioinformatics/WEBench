# WHY: numeric comparison on the fresh validation images (16-31) and combined with images 0-15; also tone-only Tc vs Tc3
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
def cen(d): return d - d.mean(1, keepdims=True)
def rep(nm, o, src):
    top = src.argmax(1); d = o - src; n = len(src)
    oc = o.copy(); t = oc[np.arange(n), top]; oc[np.arange(n), top] = -1e9; cm = t - oc.max(1)
    print("%-22s agree %2d/%d rmsCentred %.3f  cand-margin median %+.3f #neg %d  class shift %s" % (nm, (o.argmax(1)==top).sum(), n, np.sqrt((cen(d)**2).mean()), np.median(cm), (cm<0).sum(), d.mean(0)))
srcA = out(1); srcB = out(18)
print("tone-only:"); rep('Tc (gauss base)', out(11), srcA); rep('Tc3 (broad base)', out(17), srcA)
print("fresh set 16-31: source margins", np.sort(srcB,1)[:,-1]-np.sort(srcB,1)[:,-2])
rep('U2d fresh', out(19), srcB); rep('M4d fresh', out(20), srcB); rep('U2n4d fresh', out(21), srcB)
print("combined 0-31:")
rep('U2d all', np.concatenate([out(16), out(19)]), np.concatenate([srcA, srcB])); rep('M4d all', np.concatenate([out(14), out(20)]), np.concatenate([srcA, srcB]))
print("per-image rms centred err fresh:")
for nm, i in [('U2d',19), ('M4d',20), ('U2n4d',21)]: print("  %-6s" % nm, np.sqrt((cen(out(i)-srcB)**2).mean(1)))
# scale of source logits per image (std across classes) and relative error
print("source logit std per image (fresh):", srcB.std(1)); print("source logit std per image (first):", srcA.std(1))
for nm, i, s in [('U2d fresh',19,srcB), ('M4d fresh',20,srcB), ('U2d first',16,srcA), ('M4d first',14,srcA)]:
    o = out(i); a = (cen(o)*cen(s)).sum(1)/(cen(s)**2).sum(1)
    print("%-10s regression slope of candidate logits on source logits per image: mean %.3f  %s" % (nm, a.mean(), a))
