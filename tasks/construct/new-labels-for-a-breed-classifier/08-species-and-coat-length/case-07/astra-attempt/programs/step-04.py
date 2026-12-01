# WHY: Compare analytic weight transformations and inspect their coefficients, using no network evaluations.
import numpy as np
z = np.load("/work/head_weights.npz")
A, b, F, d = (z[k] for k in ("A", "b", "F", "d"))
zz = np.load("/work/group_geometry.npz")
labels, means, within = (zz[k] for k in ("groups","means","within"))
Y = np.eye(4)[labels].T
n = Y.sum(axis=1)
Ac, bc = A-A.mean(axis=0), b-b.mean()
U, s, V = np.linalg.svd(Ac, full_matrices=False)
U,s,V = U[:,:19],s[:19],V[:19]
small = np.argsort(np.linalg.norm(F,axis=1))[:8]
tau = 128*np.var(Ac[:,small])
B_ridge = (Y@U * (1/(s*s+tau)))@U.T
B_shrink = (Y@U * (np.maximum(1-tau/(s*s),0)/(s*s)))@U.T
B_sum = Y - n[:,None]/20
print("Weight-derived regularization scale:", tau)
for name, B in [("sum",B_sum),("ridge dual",B_ridge),("denoised dual",B_shrink)]:
    N = B@A
    print(name)
    print("norms:",np.round(np.linalg.norm(N,axis=1),4))
    print("bias transfer:",np.round(B@b,4))
    print("row sums:",np.round(N.sum(axis=1),4))
    print("group-row cosine:\n",np.round((N@N.T)/np.outer(np.linalg.norm(N,axis=1),np.linalg.norm(N,axis=1)),3))
    if name!="sum":
        print("Breed-row combination coefficients:\n",np.round(B,3))
m = A.mean(axis=0)
print("Head common-row summary:", m.mean(), m.min(), m.max(), m.sum())
print("Common-row correlations with fc1 sum, norm, bias:",
      [np.corrcoef(m,v)[0,1] for v in [F.sum(axis=1),np.linalg.norm(F,axis=1),d]])
print("Group mean/common-row cosine:",means@m/(np.linalg.norm(means,axis=1)*np.linalg.norm(m)))
np.savez("/work/analytic_transforms.npz", B_ridge=B_ridge, B_shrink=B_shrink, B_sum=B_sum, tau=tau)
