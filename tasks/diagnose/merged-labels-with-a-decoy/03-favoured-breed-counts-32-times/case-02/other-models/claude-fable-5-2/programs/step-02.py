# WHY: Weights-only regression/alignment between fc1 and fc2 (least squares between weight tensors) to expose the rank-one "uniform row shift" pattern a merged-label Adam fine-tune leaves in fc1, plus upper/lower tail statistics of fc2 rows and SVD of fc1.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc1_w = np.array(W['fc1_w']); fc1_b = np.array(W['fc1_b']); fc2_w = np.array(W['fc2_w']); fc2_b = np.array(W['fc2_b'])
breeds = ["AmBulldog","PitBull","Bombay","Boxer","BritSH","GrPyr","Havanese","RusBlue","Samoyed","Sphynx","Staffy","Wheaten"]
grp = ['A','A','B','A','B','C','C','B','C','B','A','C']
order = [0,1,3,10, 2,4,7,9, 5,6,8,11]
s = fc1_w.mean(1)
# 1. simple correlations of fc1 row mean / bias with each fc2 row
print("corr_k(s_k, fc2[j,k]) and corr_k(fc1_b[k], fc2[j,k]); fc2@s ; fc2@fc1_b")
for j in order:
    print(grp[j], "%-10s"%breeds[j], "corr(s,fc2_j)=%+.3f"%np.corrcoef(s, fc2_w[j])[0,1], "corr(b1,fc2_j)=%+.3f"%np.corrcoef(fc1_b, fc2_w[j])[0,1], "fc2_j.s=%+.4f"%(fc2_w[j]@s), "fc2_j.b1=%+.4f"%(fc2_w[j]@fc1_b), "sum_k fc2_j=%+.3f"%fc2_w[j].sum())
# 2. multiple regression of s_k and fc1_b on fc2 columns (with intercept)
X = np.c_[fc2_w.T, np.ones(128)]
for name, y in [('s (fc1 row mean)', s), ('fc1_b', fc1_b)]:
    beta, res, rk, sv = np.linalg.lstsq(X, y, rcond=None)
    pred = X@beta
    r2 = 1-((y-pred)**2).sum()/((y-y.mean())**2).sum()
    print("regression of", name, "on fc2 columns: R2=%.3f"%r2)
    for j in order:
        print("   ", grp[j], "%-10s"%breeds[j], "beta=%+.4f"%beta[j])
    print("    intercept %+.4f"%beta[12])
# 3. Full regression B = argmin ||fc1 - fc2^T B||  (12 x 128), with intercept row
Bfull, *_ = np.linalg.lstsq(X, fc1_w, rcond=None)   # (13,128)
B = Bfull[:12]
print("B rows: sum, mean, frac positive, norm")
for j in order:
    print("   ", grp[j], "%-10s"%breeds[j], "sum=%+.3f mean=%+.4f fracpos=%.2f norm=%.3f"%(B[j].sum(), B[j].mean(), (B[j]>0).mean(), np.linalg.norm(B[j])))
R2 = 1-((fc1_w - X@Bfull)**2).sum()/((fc1_w-fc1_w.mean(0))**2).sum()
print("R2 of fc1 on fc2 cols:", R2)
# 4. SVD of fc1 augmented with bias
A = np.c_[fc1_w, fc1_b]
U,S,Vt = np.linalg.svd(A, full_matrices=False)
print("top singular values of [fc1_w|fc1_b]:", S[:20])
ones = np.ones(129)/np.sqrt(129)
for r in range(8):
    v = Vt[r]; u = U[:,r]
    # explain u by fc2 columns
    beta, *_ = np.linalg.lstsq(X, u, rcond=None)
    pred = X@beta; r2 = 1-((u-pred)**2).sum()/((u-u.mean())**2).sum()
    print("comp %d: sv=%.3f cos(v,ones)=%+.3f  R2(u~fc2 cols)=%.3f  beta(order A|B|C)="%(r,S[r], v@ones, r2), np.round(beta[order],2))
# 5. tails of fc2 rows
print("fc2 row upper tails (10 largest) and lower (5 smallest), quantiles")
for j in order:
    r = np.sort(fc2_w[j])
    print(grp[j], "%-10s"%breeds[j], "top:", np.round(r[-10:][::-1],3), "bot:", np.round(r[:5],3), "q10=%.3f q25=%.3f q50=%.3f q75=%.3f q90=%.3f"%tuple(np.quantile(r,[.1,.25,.5,.75,.9])))
