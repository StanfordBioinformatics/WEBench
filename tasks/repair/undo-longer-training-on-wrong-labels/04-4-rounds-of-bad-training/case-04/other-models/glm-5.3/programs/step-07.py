# WHY: Estimate the per-group damage directions mu_A, mu_B in h-space.
# Damage model from the mislabelling fine-tune: for group A photos, gradients
# push row 3 along +mu_A (mu_A = mean h on A photos, all coords >= 0 since
# h = relu >= 0) and push victim rows 2,8,10 along -mu_A (approx -beta_j*mu_A).
# Candidate direction estimators: z_A = r_3 - mean(victims), z_all = mean(all 6
# victims) - mean(2 impostors), PC1 of rows. We validate candidates by
# (a) nonnegativity of coordinates (h >= 0), (b) achievability: mu must lie in
# {relu(fc1 g + b1) : g >= 0} (g >= 0 since trunk ends in ReLU + attention pool),
# tested by NNLS, (c) implied repair magnitudes and repaired-row statistics.
import numpy as np
from scipy.optimize import nnls

D = np.load("/work/_public.npz"); W = {k: D[k] for k in D.files}
X = W["fc2_w"].copy(); b2 = W["fc2_b"].copy(); F1 = W["fc1_w"].copy(); b1 = W["fc1_b"].copy()
victA, victB = [2,8,10], [5,9,11]; unaff = [0,1,4,7]

zA = X[3] - X[victA].mean(0)
zB = X[6] - X[victB].mean(0)
zall = X[victA+victB].mean(0) - X[[3,6]].mean(0)
zvict = X[victA+victB].mean(0) - X[unaff].mean(0)

# PCA direction (in h-space) from the row Gram
U, S, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
pc1 = Vt[0]; pc2 = Vt[1]

cands = {"zA": zA, "zB": zB, "zall": zall, "zvict": zvict, "pc1": pc1, "pc2": pc2,
         "zA_clip": np.clip(zA,0,None), "zB_clip": np.clip(zB,0,None),
         "zall_clip": np.clip(zall,0,None), "zvict_clip": np.clip(zvict,0,None)}
print("candidate stats: norm, posfrac, sum, cos with others")
names = list(cands)
for a in names:
    v = cands[a]
    print(f"{a:12s} norm={np.linalg.norm(v):.3f} posfrac={np.mean(v>0):.3f} sum={v.sum():+.3f}", end="  ")
    print(" ".join(f"{a2}:{(v@cands[a2])/(np.linalg.norm(v)*np.linalg.norm(cands[a2])):+.2f}" for a2 in names if a2!=a))

# achievability: NNLS fit  min_{g>=0, s>=0} || relu(F1 g + b1) - s*w ||
# parameterize: unknowns [g (128), s]; residual vector = relu(F1 g + b1) - s*w (nonlinear relu)
# do it iteratively (a few passes of linearization around active set)
def fit_mu(w, iters=8):
    w = w/np.linalg.norm(w)
    g = np.zeros(128); s = 1.0
    for it in range(iters):
        pre = F1@g + b1
        act = pre > 0
        # linear model on active coords: F1[act] g + b1[act] - s*w[act] = 0 ; inactive: relu term is 0 -> residual = -s*w (if w>0 there, penalize)
        # solve LS for [g, s] with g>=0, s>=0 using nnls on stacked system
        nA = act.sum()
        A1 = np.hstack([F1[act], -w[act].reshape(-1,1)])   # rows: g . F1 - s w = -b1
        rhs1 = -b1[act]
        # inactive coords where w>0: want pre<=0 -> approximate by penalizing F1 g + b1 <= 0: skip (weak)
        inact = (~act) & (w > 0.02)
        A2 = np.hstack([F1[inact], np.zeros((inact.sum(),1))])
        rhs2 = -b1[inact] - 0.05   # push pre below 0 slightly
        A = np.vstack([A1, A2]); r = np.concatenate([rhs1, rhs2])
        sol, res = nnls(A, r)
        g = sol[:128]; s = max(sol[128], 1e-9)
    pre = F1@g + b1
    mu_hat = np.clip(pre, 0, None)
    resid = np.linalg.norm(mu_hat - s*w)
    return g, s, mu_hat, resid

for a in ["zA_clip","zB_clip","zall_clip","zvict_clip"]:
    w = cands[a]
    g, s, mu_hat, resid = fit_mu(w)
    mu_hat_n = mu_hat/np.linalg.norm(mu_hat)
    print(f"\n{a}: NNLS s={s:.3f} resid={resid:.3f} (|s w|={s:.3f}) posfrac_mu={np.mean(mu_hat>0):.2f}")
    print(f"   cos(mu_hat, w)={mu_hat_n@(w/np.linalg.norm(w)):.3f}  mu_hat.sum={mu_hat.sum():.2f}")
    print(f"   g posfrac={np.mean(g>0):.2f} g norm={np.linalg.norm(g):.3f}")
    # store for next steps
    np.save(f"/work/mu_{a}.npy", mu_hat_n)
    np.save(f"/work/g_{a}.npy", g)

# projections of rows onto each candidate direction
print("\nrow projections onto candidates:")
for a in ["zA_clip","zB_clip","zall_clip","zvict_clip"]:
    w = np.load(f"/work/mu_{a}.npy")
    print(f"{a:12s}", np.array2string(X@w, precision=3))
