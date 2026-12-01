# WHY: Analyze pass-2 results of the diagnostic variant: check recurrence invariants of the returned states (counter 2 with true modulus 109, carry 2, register 2 loads), exactness of gates/holds and threshold margins.
import numpy as np, sys
sys.path.insert(0, '/work')
import build_gru
from build_gru import IDX, sig
np.set_printoptions(linewidth=220, precision=6)
var, meta = build_gru.build(W, N1=5)
d = np.load('/work/pass_2.npz')
x = np.load('/work/in_b.npy')
y = d['variant_n1_5__outputs']; h = d['variant_n1_5__state']; zg = d['variant_n1_5__update_gate']; rg = d['variant_n1_5__reset_gate']; ng = d['variant_n1_5__new_gate']
eps = meta['eps']; N1 = meta['N1']; N2 = meta['N2']
info = meta['info']; pidx = meta['pidx']
PE = [pidx[j] for j in info['Eset']]; PD = [pidx[j] for j in info['Dpred']]
P = h[:, :, :16]
print("P one-hot & binary:", np.all(P.sum(axis=2) == 1.0), np.unique(P))
E = P[:, :, PE].sum(axis=2)
c1 = h[:, :, IDX['c1']]; c2 = h[:, :, IDX['c2']]
print("c1 uniq", np.unique(c1), "c2 uniq", np.unique(c2), "c1 pulses", c1.sum(axis=1).astype(int), "c2 pulses", c2.sum(axis=1).astype(int))
ze1, ze2 = meta['k1']['ze'], meta['k2']['ze']
hK = h[:, :, IDX['hK']]; hM = h[:, :, IDX['hM']]
Kf = np.log1p(-hK) / np.log(ze1); Mf = np.log1p(-hM) / np.log(ze2)
K = np.rint(Kf); M = np.rint(Mf)
print("decode residual K:", np.abs(Kf - K).max(), " M:", np.abs(Mf - M).max(), " K range", K.min(), K.max(), " M range", M.min(), M.max())
# recurrences between consecutive returned states (h_0 = 0 prepended)
def prev(a):
    return np.concatenate([np.zeros_like(a[:, :1]), a[:, :-1]], axis=1)
okK = np.array_equal(K, prev(K) + prev(E) - N1 * prev(c1)); okc1 = np.array_equal(c1 == 1, K == N1)
okM = np.array_equal(M, prev(M) + prev(c1) - N2 * prev(c2)); okc2 = np.array_equal(c2 == 1, M == N2)
print("K recurrence:", okK, " c1==[K==N1]:", okc1, " M recurrence:", okM, " c2==[M==N2]:", okc2)
# hM exact values vs formula; exact reset to 0
uM = np.unique(hM)
print("num distinct hM values:", len(uM), " max dev from 1-ze^k:", np.abs(uM - (1 - ze2 ** np.rint(np.log1p(-uM) / np.log(ze2)))).max())
print("hM right after c2 pulse:", np.unique(hM[prev(c2) == 1]))
# threshold margins for carry 2 (gain G1 = 2^17 on hM)
th2 = meta['k2']['th']
below = hM[hM < th2].max(); above = hM[hM > th2].min()
print("theta2", th2, "largest hM below", below, "(M=%d)" % M[hM == below][0], "smallest above", above, "(M=%d)" % M[hM == above][0], " gain*margins:", 2.0 ** 17 * (th2 - below), 2.0 ** 17 * (above - th2))
# registers: R2 loads d1_{t-1} iff c2_{t-1}; else exact hold. value/eps vs x2_{t-2}
R1 = h[:, :, IDX['R1']]; R2 = h[:, :, IDX['R2']]; I = h[:, :, IDX['I']]; d1 = h[:, :, IDX['d1']]; d0 = h[:, :, IDX['d0']]; d2 = h[:, :, IDX['d2']]; g = h[:, :, IDX['g']]
x2 = x[:, :, 2]
def sh(a, k):
    return np.concatenate([np.zeros_like(a[:, :k]), a[:, :-k]], axis=1)
for name, Rg, cc in (("R1", R1, c1), ("R2", R2, c2)):
    load = prev(cc) == 1
    hold_ok = np.array_equal(Rg[~load], prev(Rg)[~load])
    load_dev = np.abs(Rg[load] / eps - sh(x2, 2)[load]).max() if load.any() else None
    print(name, "exact hold when no load:", hold_ok, " loads:", int(load.sum()), " max |R/eps - x2_{t-2}| at loads:", load_dev, " zero before first load:", all(np.all(Rg[s, :np.argmax(load[s])] == 0) if load[s].any() else np.all(Rg[s] == 0) for s in range(Rg.shape[0])))
print("I: I_1==0:", np.all(I[:, 0] == 0), " constant for t>=2:", np.all(I[:, 1:] == I[:, 1:2]), " max|I/eps - x2_1|:", np.abs(I[:, 1] / eps - x2[:, 0]).max())
print("delay line dev:", np.abs(d0 / eps - x2).max(), np.abs(d1 / eps - sh(x2, 1)).max(), np.abs(d2 / eps - sh(x2, 2)).max())
SD = prev(P[:, :, PD].sum(axis=2))
print("gated unit dev:", np.abs(g / eps - SD * sh(x2, 3)).max(), " exact zeros when gate off:", np.all(g[SD == 0] == 0))
# gates exactness
print("update gate distinct values (all units):", np.unique(zg)[:10], "count", len(np.unique(zg)))
print("reset gate distinct values on P/F/c1/c2/g units:", np.unique(rg[:, :, list(range(17)) + [IDX['c1'], IDX['c2'], IDX['g']]]))
print("outputs == V h + c:", np.abs(y - (h @ var['V'].T + var['c'])).max())
# c2 pulse times for the constant-(+,+) sequence and its y0/y3 around the first pulse
t2 = np.nonzero(c2[0] == 1)[0]
print("seq0 c2 pulse indices (0-based):", t2, " diffs:", np.diff(t2))
print("seq0 c1 pulse spacing uniq:", np.unique(np.diff(np.nonzero(c1[0] == 1)[0])))
t = t2[0]
print("around first c2 pulse: t, c1, c2, M, R2/eps, x2:")
for tt in range(t - 3, t + 4):
    print(tt, c1[0, tt], c2[0, tt], M[0, tt], R2[0, tt] / eps, x2[0, tt], " y0,y3:", y[0, tt, 0], y[0, tt, 3])
