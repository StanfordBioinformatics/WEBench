# WHY: Weight-only characterisation of the suspected fc1 damage: (1) relation between fc1 row means / bias and the fc2 contrast d (targets minus vanished), binned, to see sign-like saturation and magnitude; (2) the input-space pattern obtained by regressing fc1 columns on the unit-space contrast pattern (is it uniform as Adam sign-updates predict?); (3) same for control contrasts among unaffected breeds. No network is run.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=220)
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
m = fc1_w.mean(1)
d = fc2_w[T].mean(0) - fc2_w[V].mean(0)
dA = fc2_w[0] - fc2_w[[5,7,10]].mean(0); dB = fc2_w[11] - fc2_w[[1,2,6]].mean(0)
print("d stats: mean %.4f std %.4f; dA mean %.4f std %.4f; dB mean %.4f std %.4f; corr(dA,dB)=%.3f" % (d.mean(), d.std(), dA.mean(), dA.std(), dB.mean(), dB.std(), np.corrcoef(dA,dB)[0,1]))
def binned(x, y, nb=8, label=""):
    order = np.argsort(x); chunks = np.array_split(order, nb)
    print(label, "binned: x-mean -> y-mean (y-std)")
    for c in chunks:
        print("   x=%.4f  y=%.4f (%.4f) n=%d" % (x[c].mean(), y[c].mean(), y[c].std(), len(c)))
binned(d, m, 8, "m vs d")
binned(dA, m, 8, "m vs dA")
binned(dB, m, 8, "m vs dB")
binned(d, fc1_b, 8, "b1 vs d")
binned(fc2_w[0], m, 8, "m vs w0")
binned(fc2_w[11], m, 8, "m vs w11")
# multiple regression of m on all 12 fc2 rows (+const)
X = np.hstack([fc2_w.T, np.ones((128,1))])
coef, res, rk, sv = np.linalg.lstsq(X, m, rcond=None)
pred = X @ coef
print("regress m on 12 fc2 rows + const: coef:", coef, " R2=%.3f" % (1 - np.sum((m-pred)**2)/np.sum((m-m.mean())**2)))
coefb, *_ = np.linalg.lstsq(X, fc1_b, rcond=None)
predb = X @ coefb
print("regress b1 on 12 fc2 rows + const: coef:", coefb, " R2=%.3f" % (1 - np.sum((fc1_b-predb)**2)/np.sum((fc1_b-fc1_b.mean())**2)))
# input-space pattern: regress each column of fc1_w on unit pattern
def inpat(s, label):
    s0 = s - s.mean()
    r = (s0 @ fc1_w) / (s0 @ s0)           # per-column regression slope
    rb = (s0 @ fc1_b) / (s0 @ s0)
    print(label, ": slope pattern over inputs: mean %.4f std %.4f min %.4f max %.4f frac pos %.2f | bias slope %.4f | expected noise std ~ %.4f" % (r.mean(), r.std(), r.min(), r.max(), (r>0).mean(), rb, fc1_w.std()/np.sqrt(s0@s0)))
    return r
rd = inpat(np.sign(d - np.median(d)), "sign(d - med)")
rd2 = inpat(d, "d")
rA = inpat(dA, "dA"); rB = inpat(dB, "dB")
r0 = inpat(fc2_w[0], "w0"); r11 = inpat(fc2_w[11], "w11")
for j in range(12):
    inpat(fc2_w[j], "w%d" % j)
# controls
inpat(fc2_w[3]-fc2_w[8], "ctrl w3-w8"); inpat(fc2_w[4]-fc2_w[9], "ctrl w4-w9"); inpat(fc2_w[3]+fc2_w[4]-fc2_w[8]-fc2_w[9], "ctrl 3+4-8-9")
print("corr(rA, rB) = %.3f, corr(r0, r11)=%.3f" % (np.corrcoef(rA, rB)[0,1], np.corrcoef(r0, r11)[0,1]))
print("sorted rA:", np.sort(rA))
print("sorted rB:", np.sort(rB))
# column means of fc1 and their relation
cmn = fc1_w.mean(0)
print("fc1 col means sorted:", np.sort(cmn))
print("corr(col mean, rA)=%.3f corr(col mean, rB)=%.3f" % (np.corrcoef(cmn, rA)[0,1], np.corrcoef(cmn, rB)[0,1]))
