# WHY: Analyze edit directions against head weights and nonnegative-feature constraints using weights only.
import numpy as np
Z = np.load("/work/weights_copy.npz")
A, a, V = Z["fc1_w"], Z["fc1_b"], Z["fc2_w"]
cs = [1,12,19,16,3,6,7,14,5,13]
E = np.stack([Z[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("fc1 b:", a)
print("fc1 singular values:", np.linalg.svd(A,compute_uv=False))
print("Provably dead fc1 units for g>=0:", np.flatnonzero((A.max(axis=1)<=0)&(a<=0)))
print("Provably always active for g>=0:", np.flatnonzero((A.min(axis=1)>=0)&(a>=0)))
print("Edit direction correlations:")
print((E@E.T)/np.linalg.norm(E,axis=1)[:,None]/np.linalg.norm(E,axis=1)[None,:])
for j,c in enumerate(cs):
    d=E[j]; norm=np.linalg.norm(d)
    beta=np.linalg.lstsq(V.T,d,rcond=None)[0]
    resid=d-beta@V
    ix=np.argsort(np.abs(d))[-12:][::-1]
    print("\nEDIT",j, "target",c, "sum", d.sum(), "d.b1",d@a,
          "norm d.A / norm d", np.linalg.norm(d@A)/norm,
          "rowspace V residual fraction",np.linalg.norm(resid)/norm)
    print("Largest coordinates [index, edit, fc1 bias, fc1 row norm, fc1 min, fc1 max, target output weight]:")
    print(np.column_stack([ix,d[ix],a[ix],np.linalg.norm(A[ix],axis=1),A[ix].min(axis=1),A[ix].max(axis=1),V[c,ix]]))
    print("Output row alignments:", V@d/np.linalg.norm(V,axis=1)/norm)
    print("V row coefficients:",beta)
print("\nfc1 per-unit weight sums:",A.sum(axis=1))
print("fc1 positive fraction:",np.mean(A>0,axis=1))
