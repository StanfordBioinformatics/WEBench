# WHY: Weights-only diagnostic comparing source, candidate A and candidate B through the linearised map L = fc2 @ fc1 (no inputs, no network run): per-class response to a uniform feature vector, and per-class slope against leave-one-out look-alike group scores, to check that the repaired target classes are now symmetric with their partners.
import sys; sys.path.insert(0,'/work')
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
A1 = np.hstack([fc1_w, fc1_b[:,None]]); A2 = np.hstack([fc2_w, fc2_b[:,None]])
part = np.load('/work/part_patterns.npy')
nd = lambda v: v - v.mean()
slope = lambda y, s: float((nd(s) @ nd(y))/(nd(s) @ nd(s)))
def score(members, exclude):
    rest = [c for c in range(12) if c not in exclude and c not in (0,11)]
    return nd(part[members].mean(0) - part[rest].mean(0))
groups = {0: [5,7,10], 11: [1,2,6]}
def diag(name, cand):
    if cand is None:
        N1, N2 = A1, A2
    else:
        N1 = A1 + cand['U1']@cand['V1']; N2 = A2 + cand['U2']@cand['V2']
    L = N2[:,:128] @ N1[:,:128]
    print("==", name)
    print("  DC response (sum over channels of L):", L.sum(1))
    print("  L row std:", L.std(1))
    for t, van in groups.items():
        out = []
        for c in van:
            oth = [g for g in van if g != c]
            out.append(slope(L[c], score(oth, van)))
        pairs = [[g for g in van if g != c] for c in van]
        st = [slope(L[t], score(pr, van)) for pr in pairs]
        print("  group of target %d: partner leave-one-out slopes %s (mean %.3f) | target pair slopes %s (mean %.3f)" % (t, np.round(out,3), np.mean(out), np.round(st,3), np.mean(st)))
    # correlation matrix of linearised patterns within groups
    C = np.corrcoef(L)
    print("  corr L: cats (0,5),(0,7),(0,10),(5,7),(5,10),(7,10):", np.round([C[0,5],C[0,7],C[0,10],C[5,7],C[5,10],C[7,10]],3))
    print("  corr L: bulls (11,1),(11,2),(11,6),(1,2),(1,6),(2,6):", np.round([C[11,1],C[11,2],C[11,6],C[1,2],C[1,6],C[2,6]],3))
    print("  corr L: target0 with dogs:", np.round([C[0,j] for j in [1,2,3,4,6,8,9,11]],2), " Bengal with dogs:", np.round([C[5,j] for j in [1,2,3,4,6,8,9,11]],2))
diag("source", None)
for nm in ['candA','candB']:
    c = dict(np.load('/work/%s.npz' % nm)); diag(nm, c)
