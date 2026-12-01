# WHY: Compare rebuilt answer with source on pass-4 results at the output level and at the level of decoded internal quantities (counters, carries, automaton units, registers), to confirm the correspondence unit by unit.
import numpy as np, sys
sys.path.insert(0, '/work')
import build_gru
from build_gru import IDX
np.set_printoptions(linewidth=220, precision=6)
ans, meta = build_gru.build(W)
saved = np.load('/work/answer.npz')
print("answer.npz equals rebuilt:", all(np.array_equal(saved[k], ans[k]) for k in ans))
d = np.load('/work/pass_4.npz')
ys, yc, hs, hc = d['source__outputs'], d['answer__outputs'], d['source__state'], d['answer__state']
err = np.abs(ys - yc)
print("max abs err:", err.max(), " per output:", err.max(axis=(0, 1)), " per seq:", err.max(axis=(1, 2)))
info = meta['info']; pidx = meta['pidx']; eps = meta['eps']
# automaton units
ok = all(np.array_equal(hs[:, :, j] / info['scale'][j], hc[:, :, pidx[j]]) for j in info['aut'])
print("automaton units identical (after unscaling):", ok)
ze1, ze2 = meta['k1']['ze'], meta['k2']['ze']
K = np.rint(np.log1p(-hc[:, :, IDX['hK']]) / np.log(ze1)); M = np.rint(np.log1p(-hc[:, :, IDX['hM']]) / np.log(ze2))
print("K == h41/8:", np.array_equal(K, hs[:, :, 41] / 8), " M == h16/4:", np.array_equal(M, hs[:, :, 16] / 4), " c1 == h32/8:", np.array_equal(hc[:, :, IDX['c1']], hs[:, :, 32] / 8), " c2 == h8/4:", np.array_equal(hc[:, :, IDX['c2']], hs[:, :, 8] / 4))
print("distinct hK values:", len(np.unique(hc[:, :, IDX['hK']])), " max M reached:", M.max())
# analogue correspondences
x2pos = hs[:, :, 34] / 4 - hs[:, :, 26] / 8
print("d0:", np.abs(hc[:, :, IDX['d0']] / eps - x2pos).max(),
      " d1:", np.abs(hc[:, :, IDX['d1']] / eps - (hs[:, :, 6] / 2 - hs[:, :, 31] / 4)).max(),
      " d2:", np.abs(hc[:, :, IDX['d2']] / eps - (hs[:, :, 3] / 8 - hs[:, :, 2] / 4)).max(),
      " g:", np.abs(hc[:, :, IDX['g']] / eps - (hs[:, :, 4] - hs[:, :, 13]) / 0.5).max())
R1s = hs[:, :, 0] / 0.5 - hs[:, :, 36] / 4 + hs[:, :, 25] / 8 - hs[:, :, 39] / 8
Is = hs[:, :, 24] / 16 - hs[:, :, 27] + hs[:, :, 28] / 2 - hs[:, :, 7] / 0.25
R2s = hs[:, :, 15] / 0.25 - hs[:, :, 20] + hs[:, :, 30] / 16 - hs[:, :, 19] / 16
print("R1:", np.abs(hc[:, :, IDX['R1']] / eps - R1s).max(), " I:", np.abs(hc[:, :, IDX['I']] / eps - Is).max(), " R2 (both zero here):", np.abs(hc[:, :, IDX['R2']]).max(), np.abs(R2s).max())
# threshold margins actually visited for carry 1
hK = hc[:, :, IDX['hK']]; th1 = meta['k1']['th']
print("carry-1 threshold margins (x G1): below", 2.0 ** 17 * (th1 - hK[hK < th1].max()), " above", 2.0 ** 17 * (hK[hK > th1].min() - th1))
