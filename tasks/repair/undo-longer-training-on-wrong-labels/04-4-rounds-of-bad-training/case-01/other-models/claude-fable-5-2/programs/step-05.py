# WHY: Weight-only per-unit analysis of fc2 columns: for each hidden unit, mean/spread of the six vanished entries vs unaffected and target entries, to find units where the vanished rows were pushed down far more than the typical uniform shift ("suppressor" units), and relate that to fc1 row means/bias. No network is run.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
m = fc1_w.mean(1)
cv = fc2_w[V].mean(0); sv = fc2_w[V].std(0); cu = fc2_w[Uq].mean(0); su = fc2_w[Uq].std(0); ct = fc2_w[T].mean(0)
cvA = fc2_w[[5,7,10]].mean(0); cvB = fc2_w[[1,2,6]].mean(0)
print("corr(cv, m)=%.3f corr(cv, b1)=%.3f corr(cu, m)=%.3f corr(cu,b1)=%.3f corr(ct,m)=%.3f corr(ct,b1)=%.3f corr(cvA,cvB)=%.3f" % (
    np.corrcoef(cv,m)[0,1], np.corrcoef(cv,fc1_b)[0,1], np.corrcoef(cu,m)[0,1], np.corrcoef(cu,fc1_b)[0,1], np.corrcoef(ct,m)[0,1], np.corrcoef(ct,fc1_b)[0,1], np.corrcoef(cvA,cvB)[0,1]))
print("cv: mean %.4f std %.4f | cu: mean %.4f std %.4f | ct: mean %.4f std %.4f" % (cv.mean(), cv.std(), cu.mean(), cu.std(), ct.mean(), ct.std()))
print("within-column std: vanished mean %.4f, unaffected mean %.4f" % (sv.mean(), su.mean()))
order = np.argsort(cv)
print("units sorted by cv (most negative first): k cv sv | cvA cvB | cu su | w0 w11 | m b1 | fc1 row norm")
for k in list(order[:24]) + list(order[-8:]):
    print("%3d  cv=%.3f sv=%.3f | A=%.3f B=%.3f | cu=%.3f su=%.3f | w0=%.3f w11=%.3f | m=%.4f b=%.3f | rn=%.3f" % (k, cv[k], sv[k], cvA[k], cvB[k], cu[k], su[k], fc2_w[0,k], fc2_w[11,k], m[k], fc1_b[k], np.linalg.norm(fc1_w[k])))
print("sorted cv:", np.sort(cv))
print("sorted cu:", np.sort(cu))
print("sorted ct:", np.sort(ct))
# pairwise correlations between rows AFTER removing nothing vs only among 'bulk' units
# correlation matrix of vanished rows (shared pattern?) vs unaffected
print("mean pairwise corr among vanished rows: %.3f; among unaffected: %.3f; vanished-unaffected: %.3f" % (
    np.mean([np.corrcoef(fc2_w[a], fc2_w[b])[0,1] for i,a in enumerate(V) for b in V[i+1:]]),
    np.mean([np.corrcoef(fc2_w[a], fc2_w[b])[0,1] for i,a in enumerate(Uq) for b in Uq[i+1:]]),
    np.mean([np.corrcoef(fc2_w[a], fc2_w[b])[0,1] for a in V for b in Uq])))
print("cross-group vanished pairs (cat-dog) corr:", [round(np.corrcoef(fc2_w[a], fc2_w[b])[0,1],3) for a in [5,7,10] for b in [1,2,6]])
# top singular structure of vanished rows (centered per row)
Xv = fc2_w[V] - fc2_w[V].mean(1, keepdims=True)
u_, s_, vt_ = np.linalg.svd(Xv, full_matrices=False)
print("SVD of centered vanished rows: s=", s_, " u1=", u_[:,0], " v1 extreme units:", np.argsort(vt_[0])[:6], np.sort(vt_[0])[:6], np.argsort(vt_[0])[-6:], np.sort(vt_[0])[-6:])
Xu = fc2_w[Uq] - fc2_w[Uq].mean(1, keepdims=True)
print("SVD of centered unaffected rows: s=", np.linalg.svd(Xu, compute_uv=False))
Xall = fc2_w - fc2_w.mean(1, keepdims=True)
ua, sa, vta = np.linalg.svd(Xall, full_matrices=False)
print("SVD of all centered rows: s=", sa)
for a in range(4):
    print("  comp %d u=" % a, ua[:,a])
