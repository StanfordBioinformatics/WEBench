# WHY: Structural identification with a κ-free reduction.
# Model per coordinate: healthy rows r0_c = W_c - W_m with W_c = kappa*mu_c >= 0
# (mu_c = class mean of h, nonnegative since h=relu), W_m = kappa*mbar >= 0, and
# closure sum_c r0_c = 0 (exact: per-photo softmax gradient sums to zero over classes).
# Damage: victims r1_v = (1-rho_v) W_v - W_m (Adam drift -rho_v*W_v along own class
# mean, sign-consistent since h>=0 and grad = p_v*h >= 0); impostor r1_3 = W_3 +
# (rho3/4)(W_2+W_3+W_8+W_10) - W_m (photos labelled 3 = all four group-A breeds,
# equal counts, so drift is along the group mean); unaffected r1_u = (1+rhoU)W_u - W_m
# (small up-drift along own mean).
# => W = A(rho)^{-1} [r1;0] is LINEAR given rho; repaired rows r0 = W_c - W_m are
# independent of kappa. Constraints: W >= 0 (1536 ineqs), drift = rho*W <= 0.392
# (Adam bound, 392 steps x lr 1e-3). Validate on synthetic data first.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB; GA=VA+[3]; GB=VB+[6]
ADAM=0.392

def build_A(rho, rhoU, rho3, rho6):
    A = np.zeros((13,13))
    for u in U: A[u,u] = 1.0+rhoU; A[u,12] = -1.0
    for i,v in enumerate(VA): A[v,v] = 1.0-rho[i]; A[v,12] = -1.0
    for i,v in enumerate(VB): A[v,v] = 1.0-rho[3+i]; A[v,12] = -1.0
    A[3,3] = 1.0+rho3/4.0
    for v in VA: A[3,v] += rho3/4.0
    A[3,12] = -1.0
    A[6,6] = 1.0+rho6/4.0
    for v in VB: A[6,v] += rho6/4.0
    A[6,12] = -1.0
    A[12,:12] = 1.0; A[12,12] = -12.0
    return A

def solve_W(rho, rhoU, rho3, rho6, R):
    A = build_A(rho, rhoU, rho3, rho6)
    if abs(np.linalg.det(A)) < 1e-12: return None
    rhs = np.vstack([R, np.zeros((1,128))])
    W = np.linalg.solve(A, rhs)
    return W  # rows 0..11 = kappa*mu_c, row 12 = kappa*mbar

def drifts(rho, rhoU, rho3, rho6, W):
    d = {}
    for i,v in enumerate(VA): d[v] = rho[i]*W[v]
    for i,v in enumerate(VB): d[v] = rho[3+i]*W[v]
    d[3] = rho3*(W[GA].sum(0)/4.0); d[6] = rho6*(W[GB].sum(0)/4.0)
    for u in U: d[u] = rhoU*W[u]
    return d

# ---------------- synthetic validation ----------------
rng = np.random.default_rng(7)
kap = 0.35
mu = np.abs(rng.standard_normal((12,128)))*0.6+0.05
mubar = mu.mean(0)
r0_true = kap*(mu-mubar[None,:])
print("synthetic sum r0:", np.abs(r0_true.sum(0)).max())
rho_t = np.array([0.30,0.22,0.27,0.33,0.19,0.25]); rhoU_t=0.05; rho3_t=0.8; rho6_t=0.5
Rsyn = r0_true.copy()
for i,v in enumerate(VA): Rsyn[v] = r0_true[v]-rho_t[i]*kap*mu[v]
for i,v in enumerate(VB): Rsyn[v] = r0_true[v]-rho_t[3+i]*kap*mu[v]
Rsyn[3] = r0_true[3]+rho3_t*kap*mu[GA].sum(0)/4
Rsyn[6] = r0_true[6]+rho6_t*kap*mu[GB].sum(0)/4
for u in U: Rsyn[u] = r0_true[u]+rhoU_t*kap*mu[u]
W = solve_W(rho_t, rhoU_t, rho3_t, rho6_t, Rsyn)
r0_rec = W[:12]-W[12][None,:]
print("SYNTH exact-scalars recovery: max|r0_rec - r0_true| = %.5f" % np.abs(r0_rec-r0_true).max())
# recovery with WRONG scalars: does feasibility (W>=0) detect it?
viol=[]
for trial in range(8):
    rw = np.clip(rho_t*rng.uniform(0.5,1.5,6),0.01,0.9)
    Ww = solve_W(rw, rhoU_t*rng.uniform(0.5,1.5), rho3_t*rng.uniform(0.5,1.5), rho6_t*rng.uniform(0.5,1.5), Rsyn)
    viol.append((float(np.minimum(Ww,0).sum()), np.abs(Ww[:12]-Ww[12][None,:]-r0_true).max()))
for v_ in viol: print("  wrong-scalars: negW sum %.3f -> r0 error %.3f" % v_)

# ---------------- real fit ----------------
from scipy.optimize import least_squares
def residuals(p, R=R1):
    rho = p[:6]; rhoU, rho3, rho6 = p[6], p[7], p[8]
    if np.any(rho<=0.002) or np.any(rho>=0.98) or min(rhoU,rho3,rho6)<0: return np.full(1700, 10.0)
    W = solve_W(rho, rhoU, rho3, rho6, R)
    if W is None or not np.all(np.isfinite(W)): return np.full(1700, 10.0)
    neg = np.minimum(W, 0).ravel()*3.0                    # want 0
    dr = drifts(rho, rhoU, rho3, rho6, W)
    over = np.concatenate([np.maximum(np.abs(dr[c])-ADAM,0).ravel() for c in range(12)])*3.0
    return np.concatenate([neg, over])
best=None; sols=[]
for s in range(10):
    p0 = np.concatenate([np.full(6,0.25)*rng.uniform(0.5,1.5,6), [0.03, 0.5, 0.3]*rng.uniform(0.5,1.5,3)])
    r = least_squares(residuals, p0, bounds=(np.concatenate([[0.003]*6,[0,0,0]]), np.concatenate([[0.97]*6,[1.5,4,4]])),
                      xtol=1e-12, ftol=1e-12)
    sols.append((r.cost, r.x))
    if best is None or r.cost<best[0]: best=(r.cost, r.x)
sols.sort(key=lambda t:t[0])
print("\nREAL fit: best costs:", [round(s[0],5) for s in sols[:6]])
p = best[1]; rho=p[:6]; rhoU,rho3,rho6 = p[6],p[7],p[8]
W = solve_W(rho, rhoU, rho3, rho6, R1)
r0 = W[:12]-W[12][None,:]
print("best params: rho_v=%s rhoU=%.3f rho3=%.3f rho6=%.3f" % (np.array2string(rho,precision=3), rhoU, rho3, rho6))
print("W negatives: total %.4f, max %.4f, frac coords any-neg %.3f" % (np.minimum(W,0).sum(), -W.min(), (W.min(0)<0).mean()))
print("W_m stats: min %.4f mean %.4f" % (W[12].min(), W[12].mean()))
dr = drifts(rho,rhoU,rho3,rho6,W)
print("drift maxima per class:", np.array2string(np.array([np.abs(dr[c]).max() for c in range(12)]),precision=3))
print("r0 row norms:", np.array2string(np.linalg.norm(r0,axis=1),precision=3))
print("r0 coord-means:", np.array2string(r0.mean(1),precision=4))
# functional: pseudo-photos = W_c (scale-free argmax)
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])
Zd = W[:12]@R1.T; Zr = W[:12]@r0.T
print("damaged rows on pseudo-photos -> argmax:", Zd.argmax(1), "(want mislabels:", mis, ")")
print("repaired rows on pseudo-photos -> argmax:", Zr.argmax(1), "(want 0..11)")
Zr2=Zr.copy(); np.fill_diagonal(Zr2,-1e18)
print("repaired margins (diag - max offdiag):", np.array2string(np.diag(Zr)-Zr2.max(1),precision=3))
np.savez("/work/fit1.npz", p=p, W=W, r0=r0)
