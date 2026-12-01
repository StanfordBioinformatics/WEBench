# WHY: Compare Naive Mean, cand_relu_05, cand_relu_lse_mu, and cand_lda_s1 on Pass 1's strong, sign-diverse probes (Passes 1, 8, 9, 10), auditing whether cand_relu_lse_mu and cand_relu_05 track log(2 cosh(u_k)) accurately on BOTH positive and negative signs of u_k.
import numpy as np

z_src = np.load("/work/pass_1.npz")["source__outputs"]
cands = [
    ("Naive mean",       None),
    ("cand_relu_05",     np.load("/work/pass_9.npz")["cand_relu_05__outputs"]),
    ("cand_relu_lse_mu", np.load("/work/pass_8.npz")["cand_relu_lse_mu__outputs"]),
    ("cand_lda_s1",      np.load("/work/pass_10.npz")["cand_lda_s1__outputs"]),
]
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
cands[0] = ("Naive mean", z_naive)

def rc(M): return M - M.mean(axis=1, keepdims=True)
def softmax(Z):
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
def kl(P, Q): return np.mean(np.sum(P * np.log(np.maximum(P, 1e-15)/np.maximum(Q, 1e-15)), axis=1))

zn_c, zm_c, zl_c, zl2_c = rc(z_naive), rc(z_max), rc(z_lse), rc(z_lse2)
P_lse = softmax(z_lse)
P_lse2 = softmax(z_lse2 / 2.0)

print("=== Pass 1 (strong, sign-diverse probes) comparison ===")
print(f"{'Candidate':18s} | {'RMSE(max)':>9s} | {'RMSE(lse)':>9s} | {'RMSE(T2)':>8s} | {'KL(P_lse)':>9s} | {'KL(T=2)':>8s} | {'r(|u|)':>6s} | {'r(l2c)':>6s} | {'top1_max':>8s} | {'top1_lse':>8s}")
print("-" * 116)
for name, Z in cands:
    Zc = rc(Z)
    diff = Zc - zn_c
    r_abs = 0.0 if np.std(diff) < 1e-12 else np.corrcoef(diff.ravel(), rc(np.abs(u_mat)).ravel())[0, 1]
    r_l2c = 0.0 if np.std(diff) < 1e-12 else np.corrcoef(diff.ravel(), rc(u_l2c).ravel())[0, 1]
    print(f"{name:18s} | {np.sqrt(np.mean((Zc-zm_c)**2)):9.4f} | {np.sqrt(np.mean((Zc-zl_c)**2)):9.4f} | {np.sqrt(np.mean((Zc-zl2_c)**2)):8.4f} | {kl(P_lse, softmax(Z)):9.4f} | {kl(P_lse2, softmax(Z/2)):8.4f} | {r_abs:+6.3f} | {r_l2c:+6.3f} | {(np.argmax(Zc,1)==np.argmax(zm_c,1)).sum():5d}/16 | {(np.argmax(Zc,1)==np.argmax(zl_c,1)).sum():5d}/16")

# CRITICAL AUDIT: Check error on the MINORITY-sign side vs MAJORITY-sign side of u_k!
print("\n=== CRITICAL SIGN-BALANCE AUDIT on Pass 1 (RMSE vs logsumexp split by u_k > 0 vs u_k < 0) ===")
for name, Z in cands:
    Zc = rc(Z)
    err = Zc - zl_c
    # Split entries by |u_k| > 1.0 and sign of u_k
    pos_big = u_mat > 1.0
    neg_big = u_mat < -1.0
    print(f"  {name:18s} | u > +1 ({pos_big.sum():2d} cells): RMSE={np.sqrt(np.mean(err[pos_big]**2)):.3f}, mean_err={err[pos_big].mean():+.3f} | u < -1 ({neg_big.sum():2d} cells): RMSE={np.sqrt(np.mean(err[neg_big]**2)):.3f}, mean_err={err[neg_big].mean():+.3f}")

# Check specifically on the extreme examples where a wide-pair breed WINS or is top-2!
print("\n=== Per-class RMSE vs logsumexp on Pass 1 (split into u>0 and u<0 where both exist) ===")
for k, (a, b) in enumerate(pairs):
    up = u_mat[:, k] > 0.5
    un = u_mat[:, k] < -0.5
    parts = []
    for nm, Z in cands:
        e = (rc(Z) - zl_c)[:, k]
        ep = f"{e[up].mean():+.2f}" if up.sum() > 0 else "  n/a"
        en = f"{e[un].mean():+.2f}" if un.sum() > 0 else "  n/a"
        parts.append(f"{nm[:8]}:({ep}/{en})")
    print(f"  C{k}({a:2d},{b:2d}) [+{up.sum():2d}/-{un.sum():2d}]: " + "  ".join(parts))

# Check probe 07 (Keeshond +5.87 vs Birman +5.52) and probe 05 (Samoyed +1.54) specifically!
print("\n=== Specific tough probes in Pass 1 (showing argmax and margin vs logsumexp) ===")
for idx in [0, 5, 6, 7, 13]:
    lse_top2 = np.argsort(-zl_c[idx])[:2]
    row = f"  p{idx:02d} (lse top2: c{lse_top2[0]}={zl_c[idx,lse_top2[0]]:+.2f}, c{lse_top2[1]}={zl_c[idx,lse_top2[1]]:+.2f}): "
    for nm, Z in cands:
        Zc = rc(Z)
        top = int(np.argmax(Zc[idx]))
        row += f"{nm[:8]}=c{top}({Zc[idx,top]:+.2f}) "
    print(row)
