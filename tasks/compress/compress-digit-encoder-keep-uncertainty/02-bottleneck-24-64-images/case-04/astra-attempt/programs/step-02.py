# WHY: Inspect weight-only sensitivities and construct a fixed candidate family
# using generalized SVD; no network outputs or activations are computed.
import numpy as np
A0 = np.asarray(W["W"])
M = np.asarray(W["M"])
L = np.asarray(W["L"])
b = np.asarray(W["b"])
stats = np.load("/work/stats.npz")
cov, mean = stats["cov"], stats["mean"]
# Relative scaling comes from the KL curvature at the specified logvar offset -2.
A = np.vstack([M, np.sqrt(8)/np.e * L])
Q0 = A.T @ A
diag = np.diag(Q0)
print("outgoing sensitivity percentiles", np.percentile(diag, [0,10,25,50,75,90,100]))
print("weight row norm percentiles", np.percentile(np.linalg.norm(A0,axis=1), [0,10,25,50,75,90,100]))
print("linear composite spectra", np.linalg.svd(A@A0, compute_uv=False))
lo = b + np.minimum(A0, 0).sum(axis=1)
hi = b + np.maximum(A0, 0).sum(axis=1)
print("whole-box always active/inactive:", np.sum(lo>=0), np.sum(hi<=0))

def matrix_power_psd(mat, power):
    eig, vec = np.linalg.eigh(mat)
    eig = np.maximum(eig, 1e-12)
    return (vec * (eig**power)) @ vec.T

def build(name, C, Q):
    Ch = matrix_power_psd(C, .5)
    Ci = matrix_power_psd(C, -.5)
    Qh = matrix_power_psd(Q, .5)
    Qi = matrix_power_psd(Q, -.5)
    u, s, vt = np.linalg.svd(Qh @ A0 @ Ch, full_matrices=False)
    U = (Qi @ u[:,:24]) * np.sqrt(s[:24])
    V = (np.sqrt(s[:24])[:,None] * vt[:24]) @ Ci
    np.savez("/work/"+name+".npz", U=U, V=V)
    resid = Qh @ (A0-U@V) @ Ch
    print(name, "weighted relative residual", np.linalg.norm(resid)/np.linalg.norm(Qh@A0@Ch),
          "factor max", max(np.abs(U).max(),np.abs(V).max()))
    return name

base = np.outer(mean,mean)
Cs = {}
for t in [0., .2, .5]:
    Cs[t] = base + (1-t)*cov + t*np.diag(np.diag(cov)) + .0005*np.eye(64)
D = np.diag(diag + .02*diag.mean())
I = np.eye(128)
# Fixed designs, chosen before any EXECUTE measurements.
specs = [
    ("plain_svd", np.eye(64), I),
    ("input_svd", Cs[.2], I),
    ("diag_exact", Cs[0.], D),
    ("diag_shrink", Cs[.2], D),
    ("mask_half", Cs[.2], Q0+D),
    ("mask_threequarter", Cs[.2], 3*Q0+D),
    ("mask_half_wideshrink", Cs[.5], Q0+D),
    ("mask_half_exact", Cs[0.], Q0+D),
]
names = [build(*spec) for spec in specs]
np.savez("/work/design_metrics.npz", A=A, Q0=Q0, D=D, C=Cs[.2])
with open("/work/candidates.txt","w") as f:
    f.write("\n".join(names))
# Save fixed chunks for EXECUTE.
X = np.load("/work/cal.npy")
for j in range(8):
    np.save(f"/work/cal8_{j}.npy", X[8*j:8*j+8])
for j in range(4):
    np.save(f"/work/cal16_{j}.npy", X[16*j:16*j+16])
