# WHY: Build refined candidate B2 (per-row level shrink 0.75) and two pre-specified sensitivity variants of the fc1 correction (x0.75 and x1.25 on both the uniform and the group-channel terms), all from weights only, for comparison through EXECUTE. No network is run here.
import sys; sys.path.insert(0,'/work')
import numpy as np, lib
fc1_w, fc2_w = W['fc1_w'], W['fc2_w']
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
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
def extra_terms(scale):
    out = []
    for t, van in groups.items():
        S = score(van, van); pairs = [[g for g in van if g != c] for c in van]
        s_t = np.mean([slope(part[t], score(pr, van)) for pr in pairs]); s_S = np.mean([slope(S, score(pr, van)) for pr in pairs])
        kappa = (s_t - s_ref)/s_S
        u = (fc2_w[t] - rowmean_idx[t,0]) * kappa * scale
        v = np.zeros(129); v[:128] = -S
        out.append((u, v))
    return out
variants = {'candB2': 1.0, 'candBlo': 0.75, 'candBhi': 1.25}
for name, sc in variants.items():
    c, info = lib.build(W, fc1_scale=sc, extra_fc1=extra_terms(sc), shrink=0.75)
    lib.save('/work/%s.npz' % name, c)
    print(name, "saved; fc1 scale", sc, "; rank U1V1 =", np.linalg.matrix_rank(c['U1']@c['V1']), "; vanished row median shifts:", {j: round(info['delta'][j][1],4) for j in [1,2,6,5,7,10]})
