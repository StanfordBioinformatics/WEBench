# WHY: Analyze the measured activations from pass 1: activity statistics of gated units (looking for inert units), magnitude of filter units (linear regime), output variance, and check that measured filter states lie in the weight-derived 15-dim subspace.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=220)
P = np.load('/work/pass_1.npz'); S = np.load('/work/sets.npz'); R = np.load('/work/red.npz')
U = R['U']; nA = 48
for p in ['A', 'B']:
    L = S[p + '_L']; NL = S[p + '_NL']
    st = P[p + '__state']; z = P[p + '__update_gate']; r = P[p + '__reset_gate']; n = P[p + '__new_gate']; y = P[p + '__outputs']
    print("=====", p)
    print("outputs mean:", y.mean((0, 1)), " std:", y.std((0, 1)), " min:", y.min((0, 1)), " max:", y.max((0, 1)))
    print("total output variance (sum over 4):", ((y - y.mean((0, 1))) ** 2).sum(-1).mean())
    print("L units: max|state| %.4g  max|n| %.4g  rms state %.4g" % (np.abs(st[:, :, L]).max(), np.abs(n[:, :, L]).max(), np.sqrt((st[:, :, L] ** 2).mean())))
    UL = U[:nA] if p == 'A' else U[nA:]
    Qb, _ = np.linalg.qr(UL)
    sL = st[:, :, L].reshape(-1, len(L))
    res = sL - (sL @ Qb) @ Qb.T
    print("L states residual outside 15-dim subspace: rel %.3g" % (np.linalg.norm(res) / np.linalg.norm(sL)))
    print("NL unit stats (unit: state mean/std/min/max | z mean/std/min/max | r mean/std | n mean/std/min/max):")
    for j in NL:
        print("%3d: h % .3f %.3f % .3f % .3f | z %.3f %.3f %.3f %.3f | r %.3f %.3f %.3f %.3f | n % .3f %.3f % .3f % .3f" % (j, st[:, :, j].mean(), st[:, :, j].std(), st[:, :, j].min(), st[:, :, j].max(),
              z[:, :, j].mean(), z[:, :, j].std(), z[:, :, j].min(), z[:, :, j].max(), r[:, :, j].mean(), r[:, :, j].std(), r[:, :, j].min(), r[:, :, j].max(), n[:, :, j].mean(), n[:, :, j].std(), n[:, :, j].min(), n[:, :, j].max()))
