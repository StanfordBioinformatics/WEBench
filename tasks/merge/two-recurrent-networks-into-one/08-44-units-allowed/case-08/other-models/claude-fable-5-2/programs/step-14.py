# WHY: Compare candidates' outputs (pass 3) against the sources' outputs (pass 1) on the same inputs: overall and final-quarter normalized errors, per-sequence ratios, and error over time.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=220)
P1 = np.load('/work/pass_1.npz'); P3 = np.load('/work/pass_3.npz')
yA = P1['A__outputs']; yB = P1['B__outputs']
def stats(yh, y, sl=slice(None)):
    yh = yh[:, sl]; y = y[:, sl]
    num = ((yh - y) ** 2).sum((1, 2)); den = ((y - y.mean((0, 1))) ** 2).sum((1, 2))
    return np.sqrt(num.sum() / den.sum()), np.sqrt(num / den)
for name in ['cand1', 'cand2']:
    yh = P3[name + '__outputs']; st = P3[name + '__state']
    EA, pa = stats(yh[..., :4], yA); EB, pb = stats(yh[..., 4:], yB)
    FA, _ = stats(yh[..., :4], yA, slice(192, 256)); FB, _ = stats(yh[..., 4:], yB, slice(192, 256))
    print(name, "E_A %.4f  E_B %.4f  F_A %.4f  F_B %.4f" % (EA, EB, FA, FB))
    print("   per-seq sqrt ratio A:", pa); print("   per-seq sqrt ratio B:", pb)
    eA = np.sqrt(((yh[..., :4] - yA) ** 2).sum(-1).mean(0)); eB = np.sqrt(((yh[..., 4:] - yB) ** 2).sum(-1).mean(0))
    print("   rms err over time blocks of 32, A:", np.sqrt((eA ** 2).reshape(8, 32).mean(1)))
    print("   rms err over time blocks of 32, B:", np.sqrt((eB ** 2).reshape(8, 32).mean(1)))
    print("   per-output rms err A:", np.sqrt(((yh[..., :4] - yA) ** 2).mean((0, 1))), " B:", np.sqrt(((yh[..., 4:] - yB) ** 2).mean((0, 1))))
    print("   max abs err A %.4f B %.4f" % (np.abs(yh[..., :4] - yA).max(), np.abs(yh[..., 4:] - yB).max()))
    print("   linear units max|h| %.4g" % np.abs(st[..., :14]).max())
