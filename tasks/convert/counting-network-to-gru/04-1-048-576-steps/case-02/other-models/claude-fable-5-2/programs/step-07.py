# WHY: Analyze EXECUTE pass 1: compare candidate vs source outputs, and inspect returned states (exact 0/1 logic values, counter levels vs closed form, source counter units) - analysis of returned results only.
import numpy as np, json, sys
sys.path.insert(0, '/work'); import build_gru
np.set_printoptions(linewidth=220, precision=6, suppress=False)
r = np.load('/work/pass_1.npz')
print(r.files)
ys, yc = r['source__outputs'], r['answer__outputs']
hs, hc = r['source__state'], r['answer__state']
diff = np.abs(ys - yc)
print("max abs diff overall:", diff.max())
print("max per output:", diff.max(axis=(0, 1)))
print("max per sequence:", diff.max(axis=(1, 2)))
bad = np.argwhere(diff > 1e-4)
print("num bad:", len(bad), "first few:", bad[:10])
# candidate digital units
I = build_gru.IDX
dig = [I['s'], I['s2']] + list(range(2, 18)) + [I['p1'], I['p2']]
vals = np.unique(hc[:, :, dig])
print("distinct values on digital units:", vals)
print("T one-hot check (sum of 16 T units == 1 at all t):", np.all(hc[:, :, 2:18].sum(axis=2) == 1.0))
# source: counter pulses
st = json.load(open('/work/structure.json'))
e1s = hs[:, :, 12] / 2; e2s = hs[:, :, 21] / 2; n1s = hs[:, :, 33] * 16; n2s = hs[:, :, 27] / 16
print("source e1 values:", np.unique(e1s), "e2 values:", np.unique(e2s))
print("source e1 pulses per seq:", e1s.sum(axis=1), " n2 final:", n2s[:, -1], " max n1:", n1s.max(axis=1))
print("cand p1 pulses per seq:", hc[:, :, I['p1']].sum(axis=1), "p2:", hc[:, :, I['p2']].sum(axis=1))
print("p1 == e1 everywhere:", np.array_equal(hc[:, :, I['p1']], e1s))
# candidate counter levels vs closed form using source count index
P1 = build_gru.counter_params(139); P2 = build_gru.counter_params(69)
lev1 = 1 - P1['zeta'] ** n1s
print("max |c1 - (1-zeta^n1)|:", np.abs(hc[:, :, I['c1']] - lev1).max())
lev2 = 1 - P2['zeta'] ** n2s
print("max |c2 - (1-zeta2^n2)|:", np.abs(hc[:, :, I['c2']] - lev2).max())
print("first pulse times (seq 4, all pp):", np.nonzero(e1s[4])[0][:5] + 1)
