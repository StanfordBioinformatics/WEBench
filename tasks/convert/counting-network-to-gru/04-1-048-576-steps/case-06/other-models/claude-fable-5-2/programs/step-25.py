# WHY: Compare answer vs source on the stress patterns of pass 9 (outputs and decoded counters); analysis of EXECUTE results only.
import numpy as np, sys
sys.path.insert(0, '/work')
import build_gru
from build_gru import IDX
np.set_printoptions(linewidth=220, precision=6)
ans, meta = build_gru.build(W)
d = np.load('/work/pass_9.npz')
ys, yc, hs, hc = d['source__outputs'], d['answer__outputs'], d['source__state'], d['answer__state']
err = np.abs(ys - yc)
print("max abs err:", err.max(), " per seq:", err.max(axis=(1, 2)), " per output:", err.max(axis=(0, 1)))
ze1, ze2 = meta['k1']['ze'], meta['k2']['ze']
K = np.rint(np.log1p(-hc[:, :, IDX['hK']]) / np.log(ze1)); M = np.rint(np.log1p(-hc[:, :, IDX['hM']]) / np.log(ze2))
print("K == h41/8:", np.array_equal(K, hs[:, :, 41] / 8), " M == h16/4:", np.array_equal(M, hs[:, :, 16] / 4), " c1 == h32/8:", np.array_equal(hc[:, :, IDX['c1']], hs[:, :, 32] / 8))
print("carry-1 pulses per seq:", hc[:, :, IDX['c1']].sum(axis=1).astype(int), " final K:", K[:, -1], " final M:", M[:, -1])
info = meta['info']; pidx = meta['pidx']
print("automaton identical:", all(np.array_equal(hs[:, :, j] / info['scale'][j], hc[:, :, pidx[j]]) for j in info['aut']))
