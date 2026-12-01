# WHY: Fit the structural damage model to the given fc2 rows and recover the
# h-space class means m_c (12 x 128). All quantities are linear combinations of
# the given weights (no data, no network runs). Identification criteria:
# (1) all recovered m_c >= 0 (h = relu >= 0), (2) the damaged head, which
# converged on the relabelled training set, must map pseudo-photo h = m_c to the
# mislabel of class c (3 for group A victims, 6 for group B, correct for the
# unaffected), (3) plausible cluster geometry (look-alike groups).
import numpy as np
D = np.load("/work/_public.npz"); W = {k: D[k] for k in D.files}
R = W["fc2_w"].copy(); B2 = W["fc2_b"].copy()
U = [0,1,4,7]; VA = [2,8,10]; VB = [5,9,11]
mis = np.array([0,1,3,3,4,6,6,7,3,6,3,6])

def recover(kappa, beta, beta_i):
    SA = R[VA].sum(0); SB = R[VB].sum(0)
    a = {}; bc = {}
    for u in U:
        a[u] = R[u]/kappa; bc[u] = 1.0
    for v in VA+VB:
        a[v] = R[v]/(kappa-beta); bc[v] = kappa/(kappa-beta)
    q = beta_i/(4*kappa); den = 1+q
    for imp, S in ((3, SA), (6, SB)):
        a[imp] = (R[imp]/kappa - q*S/(kappa-beta))/den
        bc[imp] = (1 - q*3*kappa/(kappa-beta))/den
    sb = sum(bc.values())
    if 12 - sb < 1e-6: return None
    mbar = sum(a.values())/(12 - sb)
    M = np.stack([a[c] + bc[c]*mbar for c in range(12)])
    return M, mbar

def check(M):
    neg = np.clip(M, None, 0)
    negfrac = (M < -1e-9).mean()
    negmag = np.abs(neg).max()
    # damaged head on pseudo-photos h = m_c
    L = M @ R.T + B2[None,:]      # L[d, c] = logit c on pseudo-photo d
    pred = L.argmax(1)
    ok = (pred == mis).all()
    # margins: logit of target minus best other
    marg = np.array([L[d, mis[d]] - max(L[d, c] for c in range(12) if c != mis[d]) for d in range(12)])
    return negfrac, negmag, ok, pred, marg.min(), M @ M.T

best = []
for kappa in [0.05,0.08,0.1,0.15,0.2,0.3,0.4,0.6,0.8,1.0,1.5]:
    for br in [1.05,1.1,1.2,1.3,1.5,2,3,5,8,15]:
        beta = kappa*br
        for bir in [0.0,0.2,0.5,1,2,4,8,15]:
            beta_i = kappa*bir
            out = recover(kappa, beta, beta_i)
            if out is None: continue
            M, mbar = out
            negfrac, negmag, ok, pred, mmin, G = check(M)
            best.append((negfrac, negmag, ok, mmin, kappa, br, bir, pred.copy()))
best.sort(key=lambda t: (t[0], t[1]))
print("top by nonnegativity (negfrac, negmag, mislabel-consistent, min margin, kappa, beta/k, betai/k, pred):")
for t in best[:15]:
    print(f"negfrac={t[0]:.4f} negmag={t[1]:.4f} ok={t[2]} mmin={t[3]:+.3f} k={t[4]} b/k={t[5]} bi/k={t[6]} pred={t[7]}")
print("\nconsistent-with-mislabeling settings:")
cons = [t for t in best if t[2]]
print("count:", len(cons), "of", len(best))
for t in cons[:15]:
    print(f"negfrac={t[0]:.4f} negmag={t[1]:.4f} mmin={t[3]:+.3f} k={t[4]} b/k={t[5]} bi/k={t[6]} pred={t[7]}")
