# WHY: Compare fc2 rows along directions derived solely from fc1 weights, without evaluating any network input.
import numpy as np
F = np.asarray(W["fc1_w"])
A = np.asarray(W["fc2_w"])
b1 = np.asarray(W["fc1_b"])
print("fc1 row-mean quantiles:", np.quantile(F.mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles:", np.quantile(b1,[0,.1,.25,.5,.75,.9,1]))
U, s, Vh = np.linalg.svd(F,full_matrices=False)
print("fc1 top singular values:",np.round(s[:12],5))
u = U[:,0]
if u.sum() < 0: u = -u
print("leading left direction fraction positive:",np.mean(u>0))
print("unit: fc2 projection on fc1 row sums; leading left singular direction; composed row norm")
P = A @ F
for j in range(12):
    print(j, round(float(P[j].sum()),5), round(float(A[j]@u),5), round(float(np.linalg.norm(P[j])),5))
print("fc2 row stats within fc1 row-mean quartiles:")
order = np.argsort(F.mean(axis=1))
for k, idx in enumerate(np.array_split(order,4)):
    print("quartile",k, "fc1 mean range",np.round([F[idx].mean(axis=1).min(),F[idx].mean(axis=1).max()],5))
    print("fc2 means:",np.round(A[:,idx].mean(axis=1),5))
    print("fc2 positive fractions:",np.round((A[:,idx]>0).mean(axis=1),3))
print("fc2 max entries:",np.round(A.max(axis=1),5))
