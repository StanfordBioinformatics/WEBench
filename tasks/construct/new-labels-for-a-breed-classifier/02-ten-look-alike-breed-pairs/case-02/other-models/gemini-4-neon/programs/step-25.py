# WHY: Compare the 6 already-built pure-weight analytic candidates (Passes 2-7) against source's exact nonlinear logsumexp(z_a, z_b) and max(z_a, z_b) targets on the 16 BN-matched probes, including RMSE, KL divergence, correlation of nonlinear excess, and argmax agreement.
import numpy as np

z_src = np.load("/work/pass_2.npz")["source__outputs"]
cands_out = {
    "cand_relu_05":     np.load("/work/pass_3.npz")["cand_relu_05__outputs"],
    "cand_relu_02":     np.load("/work/pass_4.npz")["cand_relu_02__outputs"],
    "cand_relu_lse_mu": np.load("/work/pass_5.npz")["cand_relu_lse_mu__outputs"],
    "cand_lda_s1":      np.load("/work/pass_6.npz")["cand_lda_s1__outputs"],
    "cand_elem_max":    np.load("/work/pass_7.npz")["cand_elem_max__outputs"],
}

pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]

z_naive = np.zeros((16, 10))
z_max   = np.zeros((16, 10))
z_lse   = np.zeros((16, 10))
z_lse_T2 = np.zeros((16, 10))  # temperature T=2 soft logsumexp: 2*logsumexp(z/2)
u_abs   = np.zeros((16, 10))
u_l2c   = np.zeros((16, 10))

for c, (a, b) in enumerate(pairs):
    za, zb = z_src[:, a], z_src[:, b]
    z_naive[:, c] = 0.5 * (za + zb)
    z_max[:, c]   = np.maximum(za, zb)
    u = 0.5 * (za - zb)
    u_abs[:, c]   = np.abs(u)
    u_l2c[:, c]   = np.abs(u) + np.log1p(np.exp(-2.0 * np.abs(u)))
    z_lse[:, c]   = z_naive[:, c] + u_l2c[:, c]
    z_lse_T2[:, c] = z_naive[:, c] + 2.0 * (np.abs(u/2.0) + np.log1p(np.exp(-2.0 * np.abs(u/2.0))))

def row_center(M):
    return M - M.mean(axis=1, keepdims=True)

def softmax(Z):
    Zm = Z - Z.max(axis=1, keepdims=True)
    e = np.exp(Zm)
    return e / e.sum(axis=1, keepdims=True)

def kl_div(P, Q):
    return np.mean(np.sum(P * np.log(np.maximum(P, 1e-15) / np.maximum(Q, 1e-15)), axis=1))

zn_c = row_center(z_naive)
zm_c = row_center(z_max)
zl_c = row_center(z_lse)
zl2_c = row_center(z_lse_T2)
P_lse = softmax(z_lse)
P_lse2 = softmax(z_lse_T2 / 2.0)

all_cands = [("Naive mean", z_naive)] + list(cands_out.items())

print(f"{'Candidate':18s} | {'RMSE(max)':>9s} | {'RMSE(lse)':>9s} | {'RMSE(T2)':>8s} | {'KL(P_lse)':>9s} | {'KL(T=2)':>8s} | {'r(|u|)':>6s} | {'r(l2c)':>6s} | {'top1_max':>8s} | {'top1_lse':>8s}")
print("-" * 116)
for name, Z in all_cands:
    Zc = row_center(Z)
    rmse_max = np.sqrt(np.mean((Zc - zm_c)**2))
    rmse_lse = np.sqrt(np.mean((Zc - zl_c)**2))
    rmse_t2  = np.sqrt(np.mean((Zc - zl2_c)**2))
    kl1 = kl_div(P_lse, softmax(Z))
    kl2 = kl_div(P_lse2, softmax(Z / 2.0))
    diff = Zc - zn_c
    if np.std(diff) < 1e-12:
        r_abs, r_l2c = 0.0, 0.0
    else:
        r_abs = np.corrcoef(diff.ravel(), row_center(u_abs).ravel())[0, 1]
        r_l2c = np.corrcoef(diff.ravel(), row_center(u_l2c).ravel())[0, 1]
    t1_max = (np.argmax(Zc, 1) == np.argmax(zm_c, 1)).sum()
    t1_lse = (np.argmax(Zc, 1) == np.argmax(zl_c, 1)).sum()
    print(f"{name:18s} | {rmse_max:9.4f} | {rmse_lse:9.4f} | {rmse_t2:8.4f} | {kl1:9.4f} | {kl2:8.4f} | {r_abs:+6.3f} | {r_l2c:+6.3f} | {t1_max:5d}/16 | {t1_lse:5d}/16")

# Also check per-class RMSE and correlation for the top candidates!
print("\n--- Per-class correlation with centered log(2 cosh u_k) across candidates ---")
hdr = f"  {'Class':12s} | " + " | ".join([f"{nm:14s}" for nm, _ in all_cands[1:]])
print(hdr)
t_l2c = row_center(u_l2c)
for c, (a, b) in enumerate(pairs):
    vals = []
    for nm, Z in all_cands[1:]:
        d_c = (row_center(Z) - zn_c)[:, c]
        vals.append(f"{np.corrcoef(d_c, t_l2c[:, c])[0,1]:+14.3f}")
    print(f"  C{c} ({a:2d},{b:2d})   | " + " | ".join(vals))
