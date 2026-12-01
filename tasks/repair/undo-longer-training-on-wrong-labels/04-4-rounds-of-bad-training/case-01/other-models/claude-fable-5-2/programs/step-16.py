# WHY: Build candidate B = A + removal of the non-flat group-channel component of fc1 along the two target rows, with the amount set by a weights-only symmetry rule (restore the healthy leave-one-out slope of a row's partial channel pattern against its look-alike group score). No network is run here.
import sys; sys.path.insert(0,'/work')
import numpy as np, lib
np.set_printoptions(precision=4, suppress=True, linewidth=220)
fc1_w, fc2_w = W['fc1_w'], W['fc2_w']
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
rowmean_idx = fc2_w[:, idx].mean(1, keepdims=True)
Xc = (fc2_w[:, idx] - rowmean_idx).T
W1c = fc1_w[idx] - fc1_w[idx].mean(0, keepdims=True)
part = np.linalg.lstsq(Xc, W1c, rcond=None)[0]          # 12 x 128 partial channel patterns
nd = lambda v: v - v.mean()
slope = lambda y, s: float((nd(s) @ nd(y))/(nd(s) @ nd(s)))
groups = {0: [5,7,10], 11: [1,2,6]}
def score(members, exclude):
    rest = [c for c in range(12) if c not in exclude and c not in (0,11)]
    return nd(part[members].mean(0) - part[rest].mean(0))
ref = []
for t, van in groups.items():
    for c in van:
        oth = [g for g in van if g != c]
        ref.append(slope(part[c], score(oth, van)))
s_ref = float(np.mean(ref)); print("healthy leave-one-out pair slopes:", np.round(ref,3), "mean %.3f sd %.3f" % (s_ref, np.std(ref)))
extra = []; kap = {}
for t, van in groups.items():
    S = score(van, van)
    pairs = [[g for g in van if g != c] for c in van]
    s_t = np.mean([slope(part[t], score(pr, van)) for pr in pairs])
    s_S = np.mean([slope(S, score(pr, van)) for pr in pairs])
    kappa = (s_t - s_ref)/s_S
    kap[t] = kappa
    print("target %d: pair-slope %.3f, triple-score pair-slope %.3f -> kappa %.3f ; score std %.4f ; removed pattern std %.4f ; DC of partial pattern %.4f ; partial std before %.4f after %.4f" % (
        t, s_t, s_S, kappa, S.std(), kappa*S.std(), part[t].mean(), part[t].std(), (nd(part[t]) - kappa*S).std()))
    u = (fc2_w[t] - rowmean_idx[t,0]) * kappa
    v = np.zeros(129); v[:128] = -S
    extra.append((u, v))
    np.save('/work/score_%d.npy' % t, S)
cB, iB = lib.build(W, extra_fc1=extra)
lib.save('/work/candB.npz', cB)
print("candB saved; rank of U1V1:", np.linalg.matrix_rank(cB['U1']@cB['V1']), " max |U1V1| entry %.4f" % np.abs(cB['U1']@cB['V1']).max())
# check: partial pattern slopes after correction
A1n = np.hstack([W['fc1_w'], W['fc1_b'][:,None]]) + cB['U1']@cB['V1']
W1n = A1n[idx,:128] - A1n[idx,:128].mean(0, keepdims=True)
part_n = np.linalg.lstsq(Xc, W1n, rcond=None)[0]
for t, van in groups.items():
    pairs = [[g for g in van if g != c] for c in van]
    print("after: target %d partial DC %.4f std %.4f pair-slope %.3f" % (t, part_n[t].mean(), part_n[t].std(), np.mean([slope(part_n[t], score(pr, van)) for pr in pairs])))
print("after: partial DCs all rows:", part_n.mean(1))
print("corr(score_0, score_11)=%.3f" % np.corrcoef(score(groups[0],groups[0]), score(groups[11],groups[11]))[0,1])
