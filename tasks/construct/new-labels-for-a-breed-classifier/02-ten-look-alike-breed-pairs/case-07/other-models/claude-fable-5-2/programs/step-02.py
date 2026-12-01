# WHY: Weights-only geometry of the candidate "mean of the two breed rows" merge: within-pair row separations |w_a-w_b|^2, merged row norms, scores of merged rows against (centered) breed rows, and row sums vs row norms (offset consistency). No network is run.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc2_w = np.array(W['fc2_w']); fc2_b = np.array(W['fc2_b'])
names = ["Abyssinian","Birman","Bombay","Egyptian Mau","Ragdoll","Russian Blue","American Bulldog","American Pit Bull Terrier","Boxer","Havanese","Japanese Chin","Keeshond","Leonberger","Miniature Pinscher","Newfoundland","Pomeranian","Pug","Samoyed","Staffordshire Bull Terrier","Yorkshire Terrier"]
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
T = np.zeros((10,20))
for c,(a,b) in enumerate(classes):
    T[c,a] = 1; T[c,b] = 1
assert (T.sum(0) == 1).all() and (T.sum(1) == 2).all()
Wt = fc2_w - fc2_w.mean(0, keepdims=True)
K = Wt @ Wt.T
S = 0.5 * T @ fc2_w            # mean-merge rows
St = 0.5 * T @ Wt
print("within-pair |w_a - w_b|^2 per class:")
for c,(a,b) in enumerate(classes):
    d2 = np.sum((fc2_w[a]-fc2_w[b])**2)
    print("  class %d (%s + %s): |dw|^2 = %.3f, |s_c|^2 (centered) = %.3f, K_aa=%.3f K_bb=%.3f K_ab=%.3f" % (c, names[a], names[b], d2, St[c]@St[c], K[a,a], K[b,b], K[a,b]))
# scores of merged rows on centered breed rows (prototype proxy): O[c,u] = s_c . w~_u
O = St @ Wt.T
print("O = (centered merged rows) x (centered breed rows)^T  [10 x 20]:")
print(O)
cls_of = np.zeros(20, int)
for c,(a,b) in enumerate(classes):
    cls_of[a] = c; cls_of[b] = c
for u in range(20):
    c = cls_of[u]
    oth = [cc for cc in range(10) if cc != c]
    best = max(oth, key=lambda cc: O[cc,u])
    print("  breed %2d %-28s own class %d score %.3f; best other class %d score %.3f; 20-way: self %.3f, best other breed %s %.3f" % (
        u, names[u], c, O[c,u], best, O[best,u], K[u,u], names[int(np.argsort(-(K[u] - 1e9*np.eye(20)[u]))[0])], np.max(K[u] - 1e9*np.eye(20)[u])))
# offsets: row sums vs K_vv
rs = fc2_w.sum(1)
print("row sums of fc2_w:", rs)
print("K_vv:", np.diag(K))
print("corr(row sum, K_vv) = %.3f ; corr(row sum + b/ (unit mean), K_vv)" % np.corrcoef(rs, np.diag(K))[0,1])
print("fc2_b:", fc2_b, " corr(b, K_vv) = %.3f" % np.corrcoef(fc2_b, np.diag(K))[0,1])
print("mean row of fc2_w: norm %.3f, mean entry %.4f" % (np.linalg.norm(fc2_w.mean(0)), fc2_w.mean()))
# fraction of positive entries per row
print("fraction positive entries per row:", (fc2_w > 0).mean(1))
