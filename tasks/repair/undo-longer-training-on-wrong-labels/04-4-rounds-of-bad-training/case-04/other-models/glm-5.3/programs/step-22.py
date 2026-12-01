# WHY: Estimate per-victim drift directions and magnitudes.
# Facts used: (1) victim rows drift along -(nonneg direction): their gradient is
# -sum_x p_v(x) h(x) with p_v>=0, h>=0, so sign is consistent per coordinate and
# Adam's accumulated drift gamma_v[k] in [0, 392*lr]; (2) unaffected rows are
# healthy (their photos kept correct labels); (3) sum of gradients over class rows
# is exactly 0 (softmax), so healthy sum_c r0_c ~ small, giving the closure
# P = -sum_c R1_c = sum_v gamma_v - gamma_3 - gamma_6.
# Diagnostics: dip profiles of victims below the unaffected envelope; their
# within-group vs cross-group similarity; alignment with P; per-coordinate
# Adam bound (0.392).
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB
ADAM = 392e-3
MU = R[U].min(0); AU = R[U].mean(0)
P = -R.sum(0)
def cos(a,b): return float(a@b/np.linalg.norm(a)/np.linalg.norm(b))

print("=== dip profiles d_v = max(0, MU - r1_v) ===")
d = {}
for v in V:
    d[v] = np.maximum(0.0, MU - R[v])
    print(f"v={v:2d}: sum {d[v].sum():6.3f} max {d[v].max():.3f} nnz {(d[v]>1e-6).sum():3d} cos(d,P) {cos(d[v],P):+.3f} mean(d|d>0) {d[v][d[v]>1e-6].mean() if (d[v]>1e-6).any() else 0:.3f}")
print("\nwithin-group dip cosines:")
for gname, G in (("A",VA),("B",VB)):
    for i,a in enumerate(G):
        for b_ in G[i+1:]:
            if d[a].sum()>0 and d[b_].sum()>0: print(f"  group{gname}: cos(d{a},d{b_}) = {cos(d[a],d[b_]):+.3f}")
print("cross-group dip cosines:")
for a in VA:
    for b_ in VB:
        if d[a].sum()>0 and d[b_].sum()>0: print(f"  cos(d{a},d{b_}) = {cos(d[a],d[b_]):+.3f}")

print("\n=== mean-deficit profiles e_v = AU - r1_v (includes class-mean differences) ===")
for v in V:
    e = AU - R[v]
    print(f"v={v:2d}: mean {e.mean():+.4f} cos(e,P) {cos(e,P):+.3f} posfrac {(e>0).mean():.2f}")
eA = np.mean([AU-R[v] for v in VA],0); eB = np.mean([AU-R[v] for v in VB],0)
print(f"group-mean deficits: cos(eA,P) {cos(eA,P):+.3f} cos(eB,P) {cos(eB,P):+.3f} cos(eA,eB) {cos(eA,eB):+.3f}")

print("\n=== P decomposition attempt: P = aA*phiA + aB*phiB + resid ===")
phiA = d[2]+d[8]+d[10]; phiB = d[5]+d[9]+d[11]
phiA = np.maximum(phiA,0); phiB = np.maximum(phiB,0)
print("cos(phiA,phiB) =", round(cos(phiA,phiB),3), " nnzA", (phiA>1e-6).sum(), "nnzB",(phiB>1e-6).sum())
X = np.column_stack([phiA, phiB, np.ones(128)])
coef, res, *_ = np.linalg.lstsq(X, P, rcond=None)
pred = X@coef
print("LSQ P ~ aA*phiA + aB*phiB + c: aA=%.3f aB=%.3f c=%.3f  R2=%.3f  ||resid||/||P||=%.3f"
      % (coef[0],coef[1],coef[2], 1-np.var(P-pred)/np.var(P), np.linalg.norm(P-pred)/np.linalg.norm(P)))
# also try P ~ aA*phiA only, and unit vectors
for nm, basis in [("phiA only", [phiA]), ("P itself", [P])]:
    X2 = np.column_stack(basis + [np.ones(128)])
    c2, *_ = np.linalg.lstsq(X2, P, rcond=None)
    r2 = 1-np.var(P-X2@c2)/np.var(P)
    print(f"{nm}: coefs {np.round(c2,3)} R2 {r2:.3f}")

print("\n=== Adam bound check on candidate drift = d_v scaled to match mean deficit ===")
for v in V:
    phi = d[v]/ (np.linalg.norm(d[v]) if np.linalg.norm(d[v])>0 else 1)
    g_mean = 0.055/phi.mean() if phi.mean()>0 else np.inf
    g_dip = np.linalg.norm(d[v])
    print(f"v={v:2d}: g from mean-deficit {g_mean:6.3f} | ||dip|| {g_dip:.3f} | implied max coord drift (mean-deficit scale) {g_mean*phi.max():.3f} (bound {ADAM})")

print("\n=== healthy geometry reference (unaffected rows) ===")
nU = np.linalg.norm(R[U],axis=1); print("norms:", np.round(nU,3), "mean %.3f"%nU.mean())
CU = R[U]@R[U].T/np.outer(nU,nU); print("cosines:\n", np.round(CU,3))
GU = R[U]@R[U].T
print("Gram margins (diag - max offdiag):", np.round(np.diag(GU)-np.max(GU+np.eye(4)*-1e9,0),3))
# all-pairs off-diagonal values of the healthy Gram
print("healthy off-diag Gram values:", np.round(GU[np.triu_indices(4,1)],3))
