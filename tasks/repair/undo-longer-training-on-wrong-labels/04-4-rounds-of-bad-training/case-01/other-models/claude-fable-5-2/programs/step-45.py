# WHY: Weights-only reference analysis for split (positive/negative part) regressors: for every fc2 row, the partial channel pattern of its positive and negative parts (other rows unsplit), with DC, amplitude, slope on the leave-one-out look-alike group score and on the column-sum pattern. Healthy rows give the reference for how asymmetric a healthy row is; targets show the damage asymmetry. No network is run.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc1_w, fc2_w = W['fc1_w'], W['fc2_w']
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
Xc = (fc2_w[:, idx] - fc2_w[:, idx].mean(1, keepdims=True)).T          # 126 x 12
W1c = fc1_w[idx] - fc1_w[idx].mean(0, keepdims=True)
part = np.linalg.lstsq(Xc, W1c, rcond=None)[0]
nd = lambda v: v - v.mean()
sl = lambda y, s: float((nd(y) @ nd(s))/(nd(s) @ nd(s)))
pc = nd(fc1_w[idx].sum(0)/np.sqrt(len(idx)))
look = {0:[5,7,10], 5:[7,10], 7:[5,10], 10:[5,7], 11:[1,2,6], 1:[2,6], 2:[1,6], 6:[1,2], 3:[4], 4:[3], 8:[9], 9:[8]}
grp = {0:[0,5,7,10], 5:[0,5,7,10], 7:[0,5,7,10], 10:[0,5,7,10], 11:[11,1,2,6], 1:[11,1,2,6], 2:[11,1,2,6], 6:[11,1,2,6], 3:[3,4], 4:[3,4], 8:[8,9], 9:[8,9]}
def score(c):
    rest = [r for r in range(12) if r not in grp[c] and r not in (0,11)]
    return nd(part[look[c]].mean(0) - part[rest].mean(0))
E = W1c - Xc @ part; sigE = E.std()
print("row | n+ | unsplit: DC slopeS slopePC | pos-part: DC std slopeS slopePC (noise) | neg-part: DC std slopeS slopePC (noise)")
res = {}
for c in range(12):
    x = Xc[:, c]
    cols = [np.maximum(x,0), np.minimum(x,0)] + [Xc[:, r] for r in range(12) if r != c]
    Xs = np.array(cols).T; Xs = Xs - Xs.mean(0, keepdims=True)
    B = np.linalg.lstsq(Xs, W1c, rcond=None)[0]
    Ginv = np.linalg.inv(Xs.T @ Xs); nz = sigE*np.sqrt(np.diag(Ginv))[:2]
    S = score(c)
    res[c] = (B[0], B[1], S)
    print("%2d | %3d | %.3f %.2f %.2f | %.3f %.3f %.2f %.2f (%.3f) | %.3f %.3f %.2f %.2f (%.3f)" % (c, (x>0).sum(), part[c].mean(), sl(part[c],S), sl(part[c],pc),
          B[0].mean(), nd(B[0]).std(), sl(B[0],S), sl(B[0],pc), nz[0], B[1].mean(), nd(B[1]).std(), sl(B[1],S), sl(B[1],pc), nz[1]))
# standard errors of slopes on S for split parts (approx): noise/(std(S)*sqrt(128))
for c in [0, 11]:
    S = res[c][2]
    print("target %d: score std %.4f -> slope SE approx pos %.2f neg %.2f" % (c, S.std(), 0.105/(S.std()*np.sqrt(128)), 0.09/(S.std()*np.sqrt(128))))
