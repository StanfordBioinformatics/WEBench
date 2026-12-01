# WHY: Analyze pass-3 results of both diagnostic variants: recurrence invariants of returned states for both counters/carries, register loads vs inputs, exact holds, and the output read-out identity for the carry-2 / register-2 terms.
import numpy as np, sys
sys.path.insert(0, '/work')
import build_gru
from build_gru import IDX
np.set_printoptions(linewidth=220, precision=6)
d = np.load('/work/pass_3.npz')
x = np.load('/work/in_c.npy'); x2 = x[:, :, 2]
def prev(a):
    return np.concatenate([np.zeros_like(a[:, :1]), a[:, :-1]], axis=1)
def sh(a, k):
    return np.concatenate([np.zeros_like(a[:, :k]), a[:, :-k]], axis=1)
for tag, kw in (("variant_a", dict(N1=5)), ("variant_b", dict(N2=3))):
    var, meta = build_gru.build(W, **kw)
    y = d[tag + '__outputs']; h = d[tag + '__state']; zg = d[tag + '__update_gate']
    eps = meta['eps']; N1 = meta['N1']; N2 = meta['N2']; info = meta['info']; pidx = meta['pidx']
    PE = [pidx[j] for j in info['Eset']]; PD = [pidx[j] for j in info['Dpred']]
    P = h[:, :, :16]; E = P[:, :, PE].sum(axis=2)
    c1 = h[:, :, IDX['c1']]; c2 = h[:, :, IDX['c2']]
    ze1, ze2 = meta['k1']['ze'], meta['k2']['ze']
    hK = h[:, :, IDX['hK']]; hM = h[:, :, IDX['hM']]
    Kf = np.log1p(-hK) / np.log(ze1); Mf = np.log1p(-hM) / np.log(ze2); K = np.rint(Kf); M = np.rint(Mf)
    print("=====", tag, "N1", N1, "N2", N2)
    print("P one-hot:", np.all(P.sum(axis=2) == 1.0), np.unique(P), " c1,c2 uniq:", np.unique(c1), np.unique(c2))
    print("c1 pulses", c1.sum(axis=1).astype(int), " c2 pulses", c2.sum(axis=1).astype(int), " events", E.sum(axis=1).astype(int))
    print("decode residuals:", np.abs(Kf - K).max(), np.abs(Mf - M).max())
    print("K recurrence:", np.array_equal(K, prev(K) + prev(E) - N1 * prev(c1)), " c1==[K==N1]:", np.array_equal(c1 == 1, K == N1),
          " M recurrence:", np.array_equal(M, prev(M) + prev(c1) - N2 * prev(c2)), " c2==[M==N2]:", np.array_equal(c2 == 1, M == N2),
          " c1&c2 never together:", not np.any((c1 == 1) & (c2 == 1)))
    print("distinct hK:", len(np.unique(hK)), " distinct hM:", len(np.unique(hM)), " distinct update-gate values:", np.unique(zg))
    R1 = h[:, :, IDX['R1']]; R2 = h[:, :, IDX['R2']]; I = h[:, :, IDX['I']]; g = h[:, :, IDX['g']]; d2 = h[:, :, IDX['d2']]
    for name, Rg, cc in (("R1", R1, c1), ("R2", R2, c2)):
        load = prev(cc) == 1
        print(name, "exact hold:", np.array_equal(Rg[~load], prev(Rg)[~load]), " loads:", int(load.sum()), " max|R/eps - x2_{t-2}| at loads:", np.abs(Rg[load] / eps - sh(x2, 2)[load]).max())
    # abstract read-out formula (from the weight analysis) evaluated on returned states: registers as "x2 two steps before the step after the last carry"
    def reg_from_inputs(cc):
        out = np.zeros_like(x2)
        for s in range(x2.shape[0]):
            cur = 0.0
            for t in range(x2.shape[1]):
                if t >= 1 and cc[s, t - 1] == 1:
                    cur = x2[s, t - 2]
                out[s, t] = cur
        return out
    r1 = reg_from_inputs(c1); r2 = reg_from_inputs(c2)
    SD = prev(P[:, :, PD].sum(axis=2))
    tt = np.arange(x2.shape[1])[None, :]
    y0 = -0.5 - 1.5 * r1 + 1.5 * r2 + 2 * c2 + 2 * x2[:, :1] * (tt >= 1)
    y3 = 1 + 0.5 * SD * sh(x2, 3) - 0.5 * c2 + r2
    print("y0 vs formula:", np.abs(y[:, :, 0] - y0).max(), " y3 vs formula:", np.abs(y[:, :, 3] - y3).max())
    t2 = np.nonzero(c2[0] == 1)[0]
    print("seq0 (const ++): c1 spacing uniq", np.unique(np.diff(np.nonzero(c1[0] == 1)[0])), " c2 pulse idx", t2[:8], " c2 spacing uniq", np.unique(np.diff(t2)))
