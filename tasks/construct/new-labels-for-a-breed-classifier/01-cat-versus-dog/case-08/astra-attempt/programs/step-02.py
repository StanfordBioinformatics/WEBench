# WHY: Compare weight-only species contrasts and quantify overlap with within-species breed directions.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
v = A[:6].mean(0) - A[6:].mean(0)
Ac = A - A.mean(0)
R = np.concatenate((A[:6]-A[:6].mean(0), A[6:]-A[6:].mean(0)))
U, s, Vt = np.linalg.svd(R, full_matrices=False)
print("Within-species singular values:", s)
print("Fraction of contrast squared norm in within-species span:",
      np.sum((Vt[s > 1e-10] @ v)**2)/(v@v))
G = Ac @ Ac.T
print("Group mean biases:", b[:6].mean(), b[6:].mean())
print("Contrast feature-weight quantiles:", np.quantile(v, [0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm quantiles:", np.quantile(np.linalg.norm(F, axis=1), [0,.1,.25,.5,.75,.9,1]))
print("fc1 row-norm / fc2 column-norm correlation:",
      np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(Ac,axis=0))[0,1])
print("fc2 row-norm-squared / bias correlation:",np.corrcoef(np.diag(G),b)[0,1])
for lam in [10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.0]:
    if lam:
        vr = v - Vt.T @ ((s*s/(s*s+lam))*(Vt@v))
    else:
        vr = v - Vt[s>1e-10].T @ (Vt[s>1e-10]@v)
    vr *= (v@v)/(vr@v)
    coeff = np.linalg.lstsq(Ac.T,vr,rcond=None)[0]
    print("lambda",lam,"norm",np.linalg.norm(vr),
          "cosine",vr@v/(np.linalg.norm(vr)*np.linalg.norm(v)),
          "bias",coeff@b)
    print("row projections:",Ac@vr)
    print("breed coefficients:",coeff)
idx = np.argsort(np.abs(v))[::-1][:24]
for j in idx:
    print("feature",j, "contrast",v[j],"fc1 norm",np.linalg.norm(F[j]),
          "cat weights",A[:6,j],"dog weights",A[6:,j])
