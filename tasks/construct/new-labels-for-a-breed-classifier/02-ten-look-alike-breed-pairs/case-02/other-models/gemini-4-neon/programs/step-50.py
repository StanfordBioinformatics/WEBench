# WHY: Compare Naive Mean and the 5 evaluated refined pure-weight candidates on Pass 16's sign-balanced pet-archetype probes (Passes 16-21) across RMSE, KL, correlation, sign balance, and argmax agreement.
import numpy as np

z_src = np.load("/work/pass_16.npz")["source__outputs"]
pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
z_naive = np.zeros((16, 10))
z_max   = np.zeros((16, 10))
z_lse   = np.zeros((16, 10))
z_lse15 = np.zeros((16, 10))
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
    z_lse15[:, c] = z_naive[:, c] + 1.5 * (np.abs(u/1.5) + np.log1p(np.exp(-2.0 * np.abs(u/1.5))))
    z_lse2[:, c]  = z_naive[:, c] + 2.0 * (np.abs(u/2.0) + np.log1p(np.exp(-2.0 * np.abs(u/2.0))))

cands = [
    ("Naive mean",           z_naive),
    ("cand_relu_02",         np.load("/work/pass_21.npz")["cand_relu_02__outputs"]),
    ("sp8sh_T10_o0",         np.load("/work/pass_17.npz")["cand_ref_sp8sh_T10_o0__outputs"]),
    ("sp8sh_T10_o3",         np.load("/work/pass_18.npz")["cand_ref_sp8sh_l15_o3__outputs"]),
    ("sp8sh_T05_o0",         np.load("/work/pass_19.npz")["cand_ref_sp8sh_T05_o0__outputs"]),
    ("sp8sh_T05_o3",         np.load("/work/pass_20.npz")["cand_ref_sp8sh_T05_o3__outputs"]),
]

def rc(M): return M - M.mean(axis=1, keepdims=True)
def softmax(Z):
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
def kl(P, Q): return np.mean(np.sum(P * np.log(np.maximum(P, 1e-15)/np.maximum(Q, 1e-15)), axis=1))

zn_c, zm_c, zl_c, zl15_c, zl2_c = rc(z_naive), rc(z_max), rc(z_lse), rc(z_lse15), rc(z_lse2)
P1, P15, P2 = softmax(z_lse), softmax(z_lse15 / 1.5), softmax(z_lse2 / 2.0)

print("=== Pass 16 (16 diverse pet-archetype probes) FULL COMPARISON ===")
print(f"{'Candidate':16s} | {'RMSE(max)':>9s} | {'RMSE(lse)':>9s} | {'RMSE(T15)':>9s} | {'KL(T=1)':>8s} | {'KL(T=1.5)':>9s} | {'KL(T=2)':>8s} | {'r(|u|)':>6s} | {'r(l2c)':>6s} | {'t1_max':>6s} | {'t1_lse':>6s}")
print("-" * 124)
for name, Z in cands:
    Zc = rc(Z)
    diff = Zc - zn_c
    r_abs = 0.0 if np.std(diff) < 1e-12 else np.corrcoef(diff.ravel(), rc(np.abs(u_mat)).ravel())[0, 1]
    r_l2c = 0.0 if np.std(diff) < 1e-12 else np.corrcoef(diff.ravel(), rc(u_l2c).ravel())[0, 1]
    print(f"{name:16s} | {np.sqrt(np.mean((Zc-zm_c)**2)):9.4f} | {np.sqrt(np.mean((Zc-zl_c)**2)):9.4f} | {np.sqrt(np.mean((Zc-zl15_c)**2)):9.4f} | {kl(P1, softmax(Z)):8.4f} | {kl(P15, softmax(Z/1.5)):9.4f} | {kl(P2, softmax(Z/2)):8.4f} | {r_abs:+6.3f} | {r_l2c:+6.3f} | {(np.argmax(Zc,1)==np.argmax(zm_c,1)).sum():3d}/16 | {(np.argmax(Zc,1)==np.argmax(zl_c,1)).sum():3d}/16")

print("\n=== Sign-Balance Audit on Pass 16 (u > +1 vs u < -1) ===")
pos_big = u_mat > 1.0
neg_big = u_mat < -1.0
for name, Z in cands:
    err = rc(Z) - zl_c
    print(f"  {name:16s} | u > +1 ({pos_big.sum():2d}): RMSE={np.sqrt(np.mean(err[pos_big]**2)):.3f} (bias={err[pos_big].mean():+.3f}) | u < -1 ({neg_big.sum():2d}): RMSE={np.sqrt(np.mean(err[neg_big]**2)):.3f} (bias={err[neg_big].mean():+.3f})")

print("\n=== Per-class sign-split RMSE vs logsumexp on Pass 16 (wide pairs: C0, C4, C5, C6) ===")
for k, cname in [(0, "C0 Bull/Box"), (4, "C4 Kees/Sam"), (5, "C5 Hav/York"), (6, "C6 MinP/Pug")]:
    up = u_mat[:, k] > 0.5
    un = u_mat[:, k] < -0.5
    print(f"  {cname} (+:{up.sum()}/-:{un.sum()}):")
    for nm, Z in cands:
        e = (rc(Z) - zl_c)[:, k]
        print(f"    {nm:16s}: u>0 rmse={np.sqrt(np.mean(e[up]**2)):.3f} (mean={e[up].mean():+.2f}) | u<0 rmse={np.sqrt(np.mean(e[un]**2)):.3f} (mean={e[un].mean():+.2f})")

print("\n=== Probes where ANY candidate disagrees with logsumexp ===")
for idx in range(16):
    t_lse = int(np.argmax(zl_c[idx]))
    preds = [int(np.argmax(rc(Z)[idx])) for _, Z in cands]
    if any(p != t_lse for p in preds):
        top2 = np.argsort(-zl_c[idx])[:2]
        p_str = " ".join([f"{nm[:10]}:c{p}" for (nm, _), p in zip(cands, preds)])
        print(f"  p{idx:02d} lse=(c{top2[0]}:{zl_c[idx,top2[0]]:+.2f}, c{top2[1]}:{zl_c[idx,top2[1]]:+.2f}) | {p_str}")
