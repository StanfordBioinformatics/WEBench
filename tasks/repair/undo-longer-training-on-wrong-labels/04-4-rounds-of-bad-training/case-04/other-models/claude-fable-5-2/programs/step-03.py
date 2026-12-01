# WHY: Weights-only: (a) energy of fc2 rows inside top-k left singular subspace of fc1 for several k; (b) correlation/PCA of the out-of-subspace residuals of fc2 rows to see whether the fine-tune left a shared shift pattern; (c) a per-unit table (fc2 column x100, fc1 row mean x1000, bias x100) sorted by mean suppressed-row weight, to see which units carry the extreme negative weights.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc1_b = np.asarray(W['fc1_b']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
sup = [2,8,10,5,9,11]; una = [0,1,4,7]; boo = [3,6]
U, S, Vt = np.linalg.svd(fc1_w)
print("in-subspace energy (absolute) of fc2 rows for k=6..14, and out-of-subspace energy:")
for k in [6,8,9,10,11,12,14]:
    P = U[:, :k]; e_in = ((fc2_w@P)**2).sum(1); e_tot = (fc2_w**2).sum(1)
    print(k, "in:", e_in, "\n   out:", e_tot-e_in)
k = 9
P = U[:, :k]
R = fc2_w - (fc2_w@P)@P.T
Rc = R/np.linalg.norm(R, axis=1, keepdims=True)
print("\ncosines between out-of-subspace residuals (k=9):\n", Rc@Rc.T)
print("residual row means:", R.mean(1))
u_, s_, vt_ = np.linalg.svd(R[sup], full_matrices=False)
print("singular values of suppressed residuals:", s_)
phi = vt_[0]*np.sign(vt_[0].sum())
print("first PC: cos with ones %.3f, frac positive %.2f; loadings:" % (phi.sum()/np.sqrt(128), (phi>0).mean()), u_[:,0]*s_[0]*np.sign(vt_[0].sum()))
print("projection of all residual rows on first PC:", R@phi)
s_all = np.linalg.svd(R, compute_uv=False); print("singular values of all 12 residual rows:", s_all)
msup = fc2_w[sup].mean(0); muna = fc2_w[una].mean(0)
order = np.argsort(msup)
print("\nper-unit table sorted by mean suppressed weight: unit | fc2 col x100 (Aby Ben Bom BSH Mau Pyr Hav MCo RBl Sam Sph Whe) | fc1 rowmean x1000 | fc1 rownorm x100 | b1 x100")
for kk in order:
    col = np.round(fc2_w[:, kk]*100).astype(int)
    print("%3d |" % kk, " ".join("%4d" % c for c in col), "| %4d | %3d | %4d" % (round(fc1_w[kk].mean()*1000), round(np.linalg.norm(fc1_w[kk])*100), round(fc1_b[kk]*100)))
