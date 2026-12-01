# WHY: Analyze EXECUTE pass 5 (returned arrays only): output agreement of the answer with the source on the structured sequences, and pulse/level agreement.
import numpy as np, sys
sys.path.insert(0, '/work'); import build_gru
r = np.load('/work/pass_5.npz')
ys, yc = r['source__outputs'], r['answer__outputs']; hs, hc = r['source__state'], r['answer__state']
I = build_gru.IDX
d = np.abs(ys - yc)
print("max abs diff:", d.max(), " per output:", d.max(axis=(0, 1)))
print("per seq:", d.max(axis=1).max(axis=1))
e1s = hs[:, :, 12] / 2; n1s = hs[:, :, 33] * 16; n2s = hs[:, :, 27] / 16
P1 = build_gru.counter_params(139); P2 = build_gru.counter_params(69)
print("p1 == e1:", np.array_equal(hc[:, :, I['p1']], e1s), " pulses/seq:", e1s.sum(axis=1))
print("max |c1 - (1-zeta^n1)|:", np.abs(hc[:, :, I['c1']] - (1 - P1['zeta'] ** n1s)).max(), " max |c2 - (1-zeta2^n2)|:", np.abs(hc[:, :, I['c2']] - (1 - P2['zeta'] ** n2s)).max())
print("digital values:", np.unique(hc[:, :, [0, 1] + list(range(2, 18)) + [I['p1'], I['p2']]]))
print("source out0 distinct values:", np.unique(ys[:, :, 0]))
