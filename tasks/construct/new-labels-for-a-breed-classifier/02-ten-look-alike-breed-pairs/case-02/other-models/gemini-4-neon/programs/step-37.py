# WHY: Compare Naive Mean, cand_relu_05, cand_relu_lse_mu, cand_lda_s1, cand_relu_mix20_05, cand_relu_mix20_02, cand_relu_mix20_imp, and cand_relu_sym_05 on Pass 1's strong sign-diverse probes, including sign-balance auditing.
import numpy as np

z_src = np.load("/work/pass_1.npz")["source__outputs"]
pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
z_naive = np.zeros((16, 10))
z_max   = np.zeros((16, 10))
z_lse   = np.zeros((16, 10))
z_lse2  = np.zeros((16, 10))
u_mat   = np.zeros((16, 10))
u_l2c   = np.zeros((16, 10))
for c, (a, b) in enumerate(pairs):
    za, zb = z_src[:, a], z_src[:, b]
    z_naive[:, c] = 0.5 * (za + zb)
    z_max[:, c]   = np.maximum(za, zb)
    u = 0.5 * (za - zb)
    u_mat[:, c]   = u
    u_l2c[:, c]   = np.abs(u) + np.log1p(np.exp(-2.0 * np.abs(u)))
    z_lse[:, c]   = z_naive[:, c] + u_l2c[:, c]
    z_lse2[:, c]  = z_naive[:, c] + 2.0 * (np.abs(u/2.0) + np.log1p(np.exp(-2.0 * np.abs(u/2.0))))

cands = [
    ("Naive mean",        z_naive),
    ("cand_lda_s1",       np.load("/work/pass_10.npz")["cand_lda_s1__outputs"]),
    ("cand_relu_05",      np.load("/work/pass_9.npz")["cand_relu_05__outputs"]),
    ("cand_relu_sym_05",  np.load("/work/pass_14.npz")["cand_relu_sym_05__outputs"]),
    ("cand_relu_lse_mu",  np.load("/work/pass_8.npz")["cand_relu_lse_mu__outputs"]),
    ("cand_relu_mix20_05",np.load("/work/pass_11.npz")["cand_relu_mix20_05__outputs"]),
    ("cand_relu_mix20_02",np.load("/work/pass_12.npz")["cand_relu_mix20_02__outputs"]),
    ("cand_relu_mix20_imp",np.load("/work/pass_13.npz")["cand_relu_mix20_imp__outputs"]),
]

def rc(M): return M - M.mean(axis=1, keepdims=True)
def softmax(Z):
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
def kl(P, Q): return np.mean(np.sum(P * np.log(np.maximum(P, 1e-15)/np.maximum(Q, 1e-15)), axis=1))

zn_c, zm_c, zl_c, zl2_c = rc(z_naive), rc(z_max), rc(z_lse), rc(z_lse2)
P_lse = softmax(z_lse)
P_lse2 = softmax(z_lse2 / 2.0)

print("=== Pass 1 (strong, sign-diverse probes) FULL COMPARISON ===")
print(f"{'Candidate':20s} | {'RMSE(max)':>9s} | {'RMSE(lse)':>9s} | {'RMSE(T2)':>8s} | {'KL(P_lse)':>9s} | {'KL(T=2)':>8s} | {'r(|u|)':>6s} | {'r(l2c)':>6s} | {'top1_max':>8s} | {'top1_lse':>8s}")
print("-" * 118)
for name, Z in cands:
    Zc = rc(Z)
    diff = Zc - zn_c
    r_abs = 0.0 if np.std(diff) < 1e-12 else np.corrcoef(diff.ravel(), rc(np.abs(u_mat)).ravel())[0, 1]
    r_l2c = 0.0 if np.std(diff) < 1e-12 else np.corrcoef(diff.ravel(), rc(u_l2c).ravel())[0, 1]
    print(f"{name:20s} | {np.sqrt(np.mean((Zc-zm_c)**2)):9.4f} | {np.sqrt(np.mean((Zc-zl_c)**2)):9.4f} | {np.sqrt(np.mean((Zc-zl2_c)**2)):8.4f} | {kl(P_lse, softmax(Z)):9.4f} | {kl(P_lse2, softmax(Z/2)):8.4f} | {r_abs:+6.3f} | {r_l2c:+6.3f} | {(np.argmax(Zc,1)==np.argmax(zm_c,1)).sum():5d}/16 | {(np.argmax(Zc,1)==np.argmax(zl_c,1)).sum():5d}/16")

print("\n=== CRITICAL SIGN-BALANCE AUDIT on Pass 1 (RMSE vs logsumexp split by u > +1 vs u < -1) ===")
pos_big = u_mat > 1.0
neg_big = u_mat < -1.0
for name, Z in cands:
    err = rc(Z) - zl_c
    print(f"  {name:20s} | u > +1 ({pos_big.sum():2d}): RMSE={np.sqrt(np.mean(err[pos_big]**2)):.3f} (bias={err[pos_big].mean():+.3f}) | u < -1 ({neg_big.sum():2d}): RMSE={np.sqrt(np.mean(err[neg_big]**2)):.3f} (bias={err[neg_big].mean():+.3f})")

print("\n=== Class 4 (Keeshond/Samoyed) and Class 6 (MinPin/Pug) sign-split mean error vs logsumexp ===")
for k, cname in [(4, "C4 Keesh/Sam"), (6, "C6 MinP/Pug ")]:
    up = u_mat[:, k] > 0.5
    un = u_mat[:, k] < -0.5
    print(f"  {cname} (+:{up.sum()}/-:{un.sum()}):")
    for nm, Z in cands:
        e = (rc(Z) - zl_c)[:, k]
        print(f"    {nm:20s}: u>0 mean={e[up].mean():+.3f} (rmse={np.sqrt(np.mean(e[up]**2)):.3f}) | u<0 mean={e[un].mean():+.3f} (rmse={np.sqrt(np.mean(e[un]**2)):.3f})")
