# WHY: Decompose head weights into known label groups and fault contrasts; all measurements are on weights only.
import numpy as np
A = np.asarray(W["fc1_w"]); B = np.asarray(W["fc2_w"])
a = np.asarray(W["fc1_b"]); b = np.asarray(W["fc2_b"])
M = np.asarray(W["mislabel_matrix"])
N = np.flatnonzero(M.sum(1)); R = np.flatnonzero(M.sum(0))
groups = [np.r_[r,np.flatnonzero(M[:,r])] for r in R]
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("N, R, groups", N, R, groups)
Cn, Cr = B[N].mean(0), B[R].mean(0)
Bc = B-B.mean(1,keepdims=True)
print("group weight means, row norms, centered norms")
for g in groups:
    print(g, B[g].mean(1), np.linalg.norm(B[g],axis=1), np.linalg.norm(Bc[g],axis=1))
print("shared N/R means and norms", Cn.mean(), Cr.mean(), np.linalg.norm(Cn), np.linalg.norm(Cr))
print("shared N/R cosine", Cn@Cr/(np.linalg.norm(Cn)*np.linalg.norm(Cr)))
print("N/R centered mean norms", np.linalg.norm(Bc[N].mean(0)),np.linalg.norm(Bc[R].mean(0)))
print("N within-subset centered row norms", np.linalg.norm(B[N]-Cn,axis=1))
print("R within-subset centered row norms", np.linalg.norm(B[R]-Cr,axis=1))
print("bias means N/R", b[N].mean(),b[R].mean())
v = {
    "fc1_mean": A.mean(1), "fc1_bias": a, "fc1_std": A.std(1),
    "N_mean": Cn, "R_mean": Cr, "N_R": Cr-Cn,
    "fc2_colmean": B.mean(0), "fc2_colstd": B.std(0)
}
print("correlations:", list(v))
print(np.corrcoef(np.array(list(v.values()))))
print("fc2 centered cosine\n", Bc@Bc.T/np.outer(np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc,axis=1)))
print("group nonrecipient means, correlations with recipients and each other")
G = np.array([B[g[1:]].mean(0)-Cn for g in groups])
T = B[R]-Cr
print("G gram\n",G@G.T)
print("T gram\n",T@T.T)
print("T G gram\n",T@G.T)
print("centroid contrast norms (R versus other 3)")
for g in groups:
    d=B[g[0]]-B[g[1:]].mean(0)
    print(g[0],d.mean(),np.linalg.norm(d-d.mean()),(d-d.mean())@(Cr-Cn)/(np.linalg.norm(d-d.mean())*np.linalg.norm((Cr-Cn)-(Cr-Cn).mean())))
print("fc1 mean/bias/B common rows (ordered by fc1 mean):")
for i in np.argsort(A.mean(1))[::4]:
    print(i, A[i].mean(), a[i], Cn[i], Cr[i], np.linalg.norm(A[i]-A[i].mean()))
