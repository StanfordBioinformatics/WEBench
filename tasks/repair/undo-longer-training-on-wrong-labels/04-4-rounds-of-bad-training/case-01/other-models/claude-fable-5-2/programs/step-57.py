# WHY: Weights-only check of the repaired fc1 along the two target rows against sub-scores of the group score (group-minus-unaffected-dogs and group-minus-other-group/cats), compared with the partners' leave-one-out values, to see whether the single mixed score left an imbalance worth correcting. No network is run.
import sys; sys.path.insert(0,'/work')
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc1_w, fc1_b, fc2_w = W['fc1_w'], W['fc1_b'], W['fc2_w']
A1 = np.hstack([fc1_w, fc1_b[:,None]]); ans = np.load('/work/answer.npz'); N1 = A1 + ans['U1']@ans['V1']
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
wt = fc2_w - fc2_w[:, idx].mean(1, keepdims=True); Xc = wt[:, idx].T
nd = lambda v: v - v.mean()
def partial(M1):
    W1c = M1[idx,:128] - M1[idx,:128].mean(0, keepdims=True)
    return np.linalg.lstsq(Xc, W1c, rcond=None)[0]
ps, pn = partial(A1), partial(N1)
Uq = [3,4,8,9]
def two_slopes(y, a, b):
    X = np.vstack([nd(a), nd(b)]).T
    return np.linalg.lstsq(X, nd(y), rcond=None)[0]
for t, van, other in [(11, [1,2,6], [5,7,10]), (0, [5,7,10], [1,2,6])]:
    print("== target", t)
    def subscores(mem):
        return nd(ps[mem].mean(0) - ps[Uq].mean(0)), nd(ps[mem].mean(0) - ps[other].mean(0))
    refs = []
    for c_ in van:
        oth = [g for g in van if g != c_]; a, b = subscores(oth)
        s = two_slopes(ps[c_], a, b); refs.append(s)
        print("   partner %d (source) joint slopes on [grp-unaffected, grp-othergroup] from pair %s: %s" % (c_, oth, np.round(s,3)))
    refs = np.array(refs); print("   partner reference mean:", refs.mean(0))
    for lab, P in [("source", ps), ("repaired", pn)]:
        sl_all = []
        for c_ in van:
            oth = [g for g in van if g != c_]; a, b = subscores(oth); sl_all.append(two_slopes(P[t], a, b))
        print("   target %d %-8s joint slopes (mean over pairs): %s" % (t, lab, np.round(np.mean(sl_all, axis=0),3)))
    a, b = subscores(van)
    print("   corr of the two sub-scores (triple): %.2f ; stds %.3f %.3f" % (np.corrcoef(a,b)[0,1], a.std(), b.std()))
    # simple slopes on the unaffected-dog pattern and other-group pattern alone
    du = nd(ps[Uq].mean(0)); do = nd(ps[other].mean(0))
    f = lambda y, s: float((nd(y)@s)/(s@s))
    print("   slope on unaffected-dog mean pattern: source %.2f repaired %.2f ; partners (source): %s" % (f(ps[t],du), f(pn[t],du), np.round([f(ps[c_],du) for c_ in van],2)))
    print("   slope on other-group mean pattern   : source %.2f repaired %.2f ; partners (source): %s" % (f(ps[t],do), f(pn[t],do), np.round([f(ps[c_],do) for c_ in van],2)))
