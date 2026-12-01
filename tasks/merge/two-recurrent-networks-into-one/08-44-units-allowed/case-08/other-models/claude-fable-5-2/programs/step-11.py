# WHY: Compare the diagnostic candidates' outputs with the sources' outputs from pass 1 (same inputs) to validate the lossless part of the construction; also check the linear units' magnitudes.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=220)
P1 = np.load('/work/pass_1.npz'); P2 = np.load('/work/pass_2.npz')
yA = P1['A__outputs']; yB = P1['B__outputs']
def relerr(yh, y, sl=slice(None)):
    yh = yh[:, sl]; y = y[:, sl]
    return np.sqrt(((yh - y) ** 2).sum() / ((y - y.mean((0, 1))) ** 2).sum())
for name in ['diagA', 'diagB']:
    yh = P2[name + '__outputs']; st = P2[name + '__state']
    print(name, "E_A %.3g  E_B %.3g  F_A %.3g  F_B %.3g" % (relerr(yh[..., :4], yA), relerr(yh[..., 4:], yB), relerr(yh[..., :4], yA, slice(192, 256)), relerr(yh[..., 4:], yB, slice(192, 256))))
    print("   linear units: max|h| %.4g, per-unit rms:" % np.abs(st[..., :15]).max(), np.sqrt((st[..., :15] ** 2).mean((0, 1))))
