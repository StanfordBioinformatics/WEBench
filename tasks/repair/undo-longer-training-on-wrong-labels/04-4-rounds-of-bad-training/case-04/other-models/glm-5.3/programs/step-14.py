# WHY: Estimate mu = E[h] (global mean of head input; h = relu >= 0 so mu >= 0)
# from the damaged fc2 rows. Model: r1_v = (k-beta_v) delta_v - beta_v*mu for
# victims (delta_v = class deviation of h), r1_3 = k delta_3 + b*(mu + dbar_A),
# unaffected rows healthy: r1_u = k delta_u. Candidates for mu direction are
# non-positive combinations of damaged rows; we test (a) nonnegativity, (b)
# per-row projections (victims should be strongly negative, impostors positive,
# unaffected ~ 0), (c) achievability: mu must look like a mean of
# relu(fc1 g + b1) with g >= 0 (trunk ends in ReLU + nonneg attention pool).
import numpy as np
from scipy.optimize import nnls
D = np.load("/work/_public.npz"); W = {k: D[k] for k in D.files}
R1 = W["fc2_w"].astype(float); b2 = W["fc2_b"].astype(float)
F1 = W["fc1_w"].astype(float); b1 = W["fc1_b"].astype(float)
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB; mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])

def unit(v): return v/np.linalg.norm(v)
cands = {
 "neg_sum_all": -R1.sum(0),
 "neg_mean_vict": -R1[V].mean(0),
 "neg_mean_victA": -R1[VA].mean(0),
 "neg_mean_victB": -R1[VB].mean(0),
 "imp3_m_victA": R1[3]-R1[VA].mean(0),
 "imp6_m_victB": R1[6]-R1[VB].mean(0),
 "imp_sum_m_vict": R1[[3,6]].mean(0)-R1[V].mean(0),
 "neg_mean_all_m_unaff": -(R1.mean(0)-R1[U].mean(0)),
}
# PCA of the six victim rows (h-space covariance)
Xv = R1[V]-R1[V].mean(0)
_,S,Vt = np.linalg.svd(Xv, full_matrices=False)
cands["pc1_vict"] = Vt[0]; cands["pc2_vict"] = Vt[1]

print("candidate: posfrac, meancoord, norm | row projections [12]")
for name, v in cands.items():
    u = unit(v)
    print(f"{name:22s} posfrac={np.mean(v>0):.2f} meancoord={v.mean():+.4f} norm={np.linalg.norm(v):.2f}")
    print("   proj:", np.array2string(R1@u, precision=3))

# achievability: fit mu_hat by relu(fc1 g + b1), g >= 0 (scan scale s)
def achiev(u, iters=12):
    best = None
    for s0 in [0.3, 0.7, 1.5, 3.0, 6.0]:
        g = np.zeros(128); s = s0
        for it in range(iters):
            pre = F1@g + b1
            act = pre > 0
            A1 = np.hstack([F1[act], -u[act].reshape(-1,1)]); r1_ = -b1[act]
            inact = (~act) & (u > 0.01)
            A2 = np.hstack([F1[inact], np.zeros((inact.sum(),1))]); r2_ = -b1[inact]-0.03
            A = np.vstack([A1, A2]); r = np.concatenate([r1_, r2_])
            sol,_ = nnls(A, r)
            g = sol[:128]; s = max(sol[128], 1e-9)
        mu_hat = np.clip(F1@g+b1, 0, None)
        c = mu_hat@u/np.linalg.norm(mu_hat)
        if best is None or c > best[0]: best = (c, s, g.copy(), mu_hat.copy())
    return best

print("\nachievable fit quality (cos between fc1-relu-image and candidate):")
for name in cands:
    u = unit(np.clip(cands[name], 0, None)) if np.mean(cands[name]>0)>0.5 else unit(cands[name])
    c, s, g, mu_hat = achiev(u)
    print(f"{name:22s} cos={c:.3f} s={s:.3f} ||g||={np.linalg.norm(g):.2f} mu_posfrac={np.mean(mu_hat>0):.2f} mu_meancoord={mu_hat.mean():.3f}")
np.save("/work/cands.npy", np.array([cands[k] for k in cands], dtype=object), allow_pickle=True)
print("\nT = -sum(unaffected rows): norm", np.linalg.norm(-R1[U].sum(0)), " meancoord", (-R1[U].sum(0)).mean())
print("sum(all damaged rows) meancoord:", R1.sum(0).mean())
