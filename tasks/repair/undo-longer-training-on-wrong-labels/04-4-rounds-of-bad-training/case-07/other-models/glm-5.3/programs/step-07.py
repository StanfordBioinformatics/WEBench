# WHY: Test the structured-damage model on the augmented rows R=[fc2_w|fc2_b]:
# (1) residuals E_a = R_a - c (c = mean row) and their norms/cosines: suppressed rows
#     should retain distinct member components; target rows should be member-"heavy";
# (2) KEY TEST: regress the target rows R_3, R_9 on their groups' suppressed rows
#     (with unaffected rows as gauge absorbers): under the model the target row
#     contains +k_b*mu_b while row b contains eps_b*mu_b, so the fit should be strong;
# (3) norm-based estimator of the amplification ratios beta_b = lambda_hat/|E_b| - 1.
# All computations are on the given weights only (allowed).
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
fc2_w = D['fc2_w']; fc2_b = D['fc2_b']
nm = ['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']
R = np.hstack([fc2_w, fc2_b[:,None]])           # 12 x 129 augmented rows
c = R.mean(0)
E = R - c
nE = np.linalg.norm(E, axis=1)
print("augmented residual norms |R_a - mean|:")
for a in range(12):
    tag = 'una' if a in [1,2,7,10] else ('TGT' if a in [3,9] else 'SUP')
    print("  %2d %-4s %s  |R|=%.3f  |E|=%.3f" % (a, nm[a], tag, np.linalg.norm(R[a]), nE[a]))
CE = (E @ E.T)/np.outer(nE,nE)
print("\nresidual cosines (rows minus mean):")
print("      " + " ".join("%5s"%nm[j][:5] for j in range(12)))
for i in range(12):
    print("%5s "%nm[i][:5] + " ".join("%5.2f"%CE[i,j] for j in range(12)))

def regress(y, X, names):
    beta,_,_,_ = np.linalg.lstsq(X, y, rcond=None)
    fit = X@beta
    r2 = 1-(np.linalg.norm(y-fit)**2)/(np.linalg.norm(y)**2)
    print("   coefs:", dict(zip(names, np.round(beta,3))), " R2=%.3f  ||res||=%.3f ||y||=%.3f" % (r2, np.linalg.norm(y-fit), np.linalg.norm(y)))
    return beta, r2

print("\n--- target rows regressed on their group's suppressed rows ---")
print("R_3 on [R_4,R_8,R_11]:");        b1,_ = regress(R[3], R[[4,8,11]].T, ['R4','R8','R11'])
print("R_3 on [R_4,R_8,R_11,+una]");   b2,_ = regress(R[3], R[[4,8,11,1,2,7,10]].T, ['R4','R8','R11','R1','R2','R7','R10'])
print("R_9 on [R_0,R_5,R_6]:");        b3,_ = regress(R[9], R[[0,5,6]].T, ['R0','R5','R6'])
print("R_9 on [R_0,R_5,R_6,+una]");   b4,_ = regress(R[9], R[[0,5,6,1,2,7,10]].T, ['R0','R5','R6','R1','R2','R7','R10'])
print("CONTROLS (should be weak):")
print("R_1 (una) on [R_4,R_8,R_11]:"); regress(R[1], R[[4,8,11]].T, ['R4','R8','R11'])
print("R_1 (una) on [R_0,R_5,R_6]:"); regress(R[1], R[[0,5,6]].T, ['R0','R5','R6'])
print("R_3 on [una rows only]:");      regress(R[3], R[[1,2,7,10]].T, ['R1','R2','R7','R10'])
print("R_2 (una) on [R_1,R_7,R_10] + others (healthy-pair control):"); regress(R[2], R[[1,7,10,4,8,11]].T, ['R1','R7','R10','R4','R8','R11'])

print("\n--- norm-based estimator ---")
lamU = np.median(nE[[1,2,7,10]])
print("lambda_hat (median unaffected residual norm) = %.3f  (unaffected: %s)" % (lamU, np.round(nE[[1,2,7,10]],3)))
for b in [0,4,5,6,8,11]:
    print("  breed %2d: |E|=%.3f  beta_norm = lam/|E|-1 = %.3f" % (b, nE[b], lamU/nE[b]-1))
