# WHY: Evaluate the answer candidate over all 24 measured sequences with the grader's statistics: E and F per source, plus delta-method 95% upper bounds with sequences as independent observations.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=220)
P1 = np.load('/work/pass_1.npz'); P3 = np.load('/work/pass_3.npz'); P4 = np.load('/work/pass_4.npz'); P5 = np.load('/work/pass_5.npz'); P6 = np.load('/work/pass_6.npz')
yA = np.concatenate([P1['A__outputs'], P4['A__outputs'], P5['A__outputs']]); yB = np.concatenate([P1['B__outputs'], P4['B__outputs'], P5['B__outputs']])
yh = np.concatenate([P3['cand1__outputs'], P6['answer__outputs']])
print(yA.shape, yB.shape, yh.shape)
def gate(yh, y, sl):
    yh = yh[:, sl]; y = y[:, sl]
    num = ((yh - y) ** 2).sum((1, 2)); den = ((y - y.mean((0, 1))) ** 2).sum((1, 2))
    n = len(num); Rr = num.sum() / den.sum()
    # delta method for ratio of means
    resid = num - Rr * den
    var = resid.var(ddof=1) / n / den.mean() ** 2
    up = Rr + 1.96 * np.sqrt(var)
    return np.sqrt(Rr), np.sqrt(up), np.sqrt(num / den)
for nm, y, cols in [('A', yA, slice(0, 4)), ('B', yB, slice(4, 8))]:
    E, Eu, per = gate(yh[..., cols], y, slice(None)); F, Fu, perF = gate(yh[..., cols], y, slice(192, 256))
    print("%s: E %.5f (95%% upper %.5f)  F %.5f (95%% upper %.5f)  per-seq E max %.5f, per-seq F max %.5f" % (nm, E, Eu, F, Fu, per.max(), perF.max()))
    print("   per-seq E:", per)
    print("   max abs err:", np.abs(yh[..., cols] - y).max())
