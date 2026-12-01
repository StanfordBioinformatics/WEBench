
import numpy as np, lib
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
def fc1_terms(W, scale_t=1.0, f_v=1.35, zero_units=(53,14)):
    fc1_w, fc2_w = W['fc1_w'], W['fc2_w']
    keep = np.ones(128,bool); keep[list(zero_units)] = False; idx = np.where(keep)[0]
    rowmean_idx = fc2_w[:, idx].mean(1, keepdims=True)
    Xc = (fc2_w[:, idx] - rowmean_idx).T
    W1c = fc1_w[idx] - fc1_w[idx].mean(0, keepdims=True)
    part = np.linalg.lstsq(Xc, W1c, rcond=None)[0]
    nd = lambda v: v - v.mean()
    slope = lambda y, s: float((nd(s) @ nd(y))/(nd(s) @ nd(s)))
    groups = {0: [5,7,10], 11: [1,2,6]}
    def score(members, exclude):
        rest = [c for c in range(12) if c not in exclude and c not in (0,11)]
        return nd(part[members].mean(0) - part[rest].mean(0))
    ref = [slope(part[c], score([g for g in van if g != c], van)) for t, van in groups.items() for c in van]
    s_ref = float(np.mean(ref))
    out = []; kap = {}
    for t, van in groups.items():
        S = score(van, van); pairs = [[g for g in van if g != c] for c in van]
        s_t = np.mean([slope(part[t], score(pr, van)) for pr in pairs]); s_S = np.mean([slope(S, score(pr, van)) for pr in pairs])
        kappa = (s_t - s_ref)/s_S; kap[t] = kappa
        u = (fc2_w[t] - rowmean_idx[t,0]) * kappa * scale_t
        v = np.zeros(129); v[:128] = -S
        out.append((u, v))
    if f_v is not None and f_v != 1.0:
        fs = f_v if isinstance(f_v, dict) else {j: f_v for j in V}
        for j in V:
            u = (fc2_w[j] - rowmean_idx[j,0]) * (fs[j] - 1.0)
            v = np.zeros(129); v[:128] = nd(part[j])
            out.append((u, v))
    return out, kap, part
def build_full(W, scale_dc=1.0, scale_t=1.0, f_v=1.35, margin_v=0.0, margin_t=0.0, shrink=0.75, **kw):
    extra, kap, part = fc1_terms(W, scale_t=scale_t, f_v=f_v)
    c, info = lib.build(W, fc1_scale=scale_dc, extra_fc1=extra, shrink=shrink, margin_v=margin_v, margin_t=margin_t, **kw)
    info['kappa'] = kap
    return c, info
