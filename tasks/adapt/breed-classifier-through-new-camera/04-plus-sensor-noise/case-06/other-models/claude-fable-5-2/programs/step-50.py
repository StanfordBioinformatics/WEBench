# WHY: numeric comparison on both synthetic sets (EXECUTE results) for the candidates run so far, incl. the residual-term design M2dR
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
def cen(d): return d - d.mean(1, keepdims=True)
srcA = out(1); srcB = out(18)
def rep(nm, o, src):
    top = src.argmax(1); d = o - src; n = len(src)
    oc = o.copy(); t = oc[np.arange(n), top]; oc[np.arange(n), top] = -1e9; cm = t - oc.max(1)
    print("%-12s agree %2d/%d rmsCentred %.3f  cand-margin median %+.3f #neg %d  class shift %s" % (nm, (o.argmax(1)==top).sum(), n, np.sqrt((cen(d)**2).mean()), np.median(cm), (cm<0).sum(), d.mean(0)))
    return cm
print("first set (0-15):")
for nm, i in [('M1d',23), ('M2d',24), ('M2dR',26), ('M4d',14), ('U2d',16)]: rep(nm, out(i), srcA)
print("fresh set (16-31):")
for nm, i in [('M2dR',27), ('M4d',20), ('U2n4d',21), ('U2d',19)]: rep(nm, out(i), srcB)
print("per-image rms fresh: M2dR", np.sqrt((cen(out(27)-srcB)**2).mean(1))); print("                     M4d ", np.sqrt((cen(out(20)-srcB)**2).mean(1)))
print("combined 32: M2dR rms %.3f ; M4d rms %.3f ; U2d rms %.3f" % tuple(np.sqrt((cen(np.concatenate([out(a)-srcA, out(b)-srcB]))**2).mean()) for a,b in [(26,27),(14,20),(16,19)]))
P = np.load('/work/photos.npy')
for i in (1, 3, 5, 13, 20, 23, 29):
    p = P[i]; lum = p.mean(0)
    print("img %2d: mean rgb %s std %.3f  dark(<0.12) %.2f bright(>0.88) %.2f  hf-energy %.4f" % (i, p.mean((1,2)), p.std(), (lum<0.12).mean(), (lum>0.88).mean(), ((p[:,:,1:]-p[:,:,:-1])**2).mean()))
print("all images mean hf-energy %.4f, mean std %.3f" % (((P[:32,:,:,1:]-P[:32,:,:,:-1])**2).mean(), P[:32].std((1,2,3)).mean()))
