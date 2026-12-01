# WHY: Compare candidate outputs with source outputs from pass 1 (analysis of EXECUTE results) and inspect internal states for consistency with my reading.
import numpy as np, sys
np.set_printoptions(linewidth=220, precision=6, suppress=False)
d = np.load('/work/pass_1.npz')
print(d.files)
ys, yc = d['source__outputs'], d['answer__outputs']
hs, hc = d['source__state'], d['answer__state']
err = np.abs(ys - yc)
print("max abs err overall:", err.max())
print("max per output:", err.max(axis=(0, 1)))
print("max per sequence:", err.max(axis=(1, 2)))
bad = np.argwhere(err > 1e-6)
print("num entries > 1e-6:", len(bad))
if len(bad):
    print(bad[:40])
    s, t, j = bad[0]
    lo = max(0, t - 3)
    print("first bad seq", s, "t(0-based)", t, "out", j)
    print("source y", ys[s, lo:t + 4])
    print("cand   y", yc[s, lo:t + 4])
# internal: counts of carry pulses in candidate vs source
sys.path.insert(0, '/work')
from build_gru import IDX
c1 = hc[:, :, IDX['c1']]; c2 = hc[:, :, IDX['c2']]
print("candidate c1 pulses per seq:", c1.sum(axis=1), " c2:", c2.sum(axis=1))
print("source h32 pulses per seq:", (hs[:, :, 32] > 0).sum(axis=1), " h8:", (hs[:, :, 8] > 0).sum(axis=1))
print("source h32 values:", np.unique(hs[:, :, 32]), " h41 max:", hs[:, :, 41].max(), " h16 final:", hs[:, -1, 16], "h16 max", hs[:, :, 16].max())
print("carry timing identical:", np.array_equal(c1 > 0.5, hs[:, :, 32] > 0))
# digital exactness in candidate
P = hc[:, :, :16]
print("P values:", np.unique(P), " one-hot:", np.all(P.sum(axis=2) == 1.0))
print("F values:", np.unique(hc[:, :, IDX['F']]), "F at t=1:", hc[:, 0, IDX['F']], "sum over t:", hc[:, :, IDX['F']].sum(axis=1))
print("c1 values:", np.unique(c1), "c2 values:", np.unique(c2))
print("spare units max abs:", np.abs(hc[:, :, 28:]).max())
print("hK range:", hc[:, :, IDX['hK']].min(), hc[:, :, IDX['hK']].max(), " hM range:", hc[:, :, IDX['hM']].min(), hc[:, :, IDX['hM']].max())
