# WHY: Inspect ExUB(ReLU_b) weight structure, verify multi-start convergence and parameter robustness, and construct /work/answer.npz.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

breeds = [
    "0:Abyss", "1:Bengl", "2:Birmn", "3:Bomby", "4:BritS",
    "5:MainC", "6:Persn", "7:Ragdl", "8:AmBld", "9:AmPit",
    "10:Bass", "11:Beag", "12:Cock", "13:Sett", "14:Kees",
    "15:Leon", "16:MinP", "17:Newf", "18:Pug",  "19:Samo"
]
pairs = [
    (10, 11), # class 0: Basset Hound, Beagle
    (5, 6),   # class 1: Maine Coon, Persian
    (14, 19), # class 2: Keeshond, Samoyed
    (15, 17), # class 3: Leonberger, Newfoundland
    (3, 4),   # class 4: Bombay, British Shorthair
    (0, 1),   # class 5: Abyssinian, Bengal
    (16, 18), # class 6: Miniature Pinscher, Pug
    (8, 9),   # class 7: American Bulldog, American Pit Bull Terrier
    (12, 13), # class 8: English Cocker Spaniel, English Setter
    (2, 7),   # class 9: Birman, Ragdoll
]
assert sorted([b for p in pairs for b in p]) == list(range(20))
breed_to_cls = {b: cid for cid, p in enumerate(pairs) for b in p}
cls_idx = np.array([breed_to_cls[u] for u in range(20)])

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)

A = np.zeros((10, 20)); B = np.zeros((10, 20))
for cid, (u, v) in enumerate(pairs):
    A[cid, u] = 0.5; A[cid, v] = 0.5
    B[cid, u] = 1.0; B[cid, v] = -1.0

ones20 = np.ones((20, 1)) / np.sqrt(20.0)
Q19 = np.linalg.svd(np.eye(20) - ones20 @ ones20.T)[0][:, :19]

def make_S_relu_b(sig_g):
    S_W1 = W1 @ W1.T
    s_a = sig_g * np.sqrt(np.diag(S_W1))
    t0 = b1 / (s_a + 1e-12)
    p0 = norm.cdf(t0)
    phi0 = norm.pdf(t0)
    h_mu = b1 * p0 + s_a * phi0
    h_var = (b1**2 + s_a**2) * p0 + b1 * s_a * phi0 - h_mu**2
    Cov_a = (sig_g**2) * S_W1
    S = np.outer(p0, p0) * Cov_a + 0.5 * np.outer(phi0 / s_a, phi0 / s_a) * (Cov_a**2)
    np.fill_diagonal(S, h_var)
    return S

def lda_C_gamma(G_des, alpha=0.025):
    MG = A @ G_des @ B.T; DG = B @ G_des @ B.T
    K = alpha * MG @ np.linalg.inv(np.eye(10) + alpha * DG)
    C_mat = A - K @ B
    C_mat = C_mat - C_mat.mean(axis=0, keepdims=True)
    gamma = 0.125 * np.diag(DG) + 0.5 * np.sum(K * MG, axis=1) - K @ np.diag(MG)
    gamma -= gamma.mean()
    return C_mat, gamma

def solve_exact_ub(G_des, init_C, init_gam):
    Ez = G_des - 0.5 * np.diag(G_des)[:, None]
    Ez_q = Q19.T @ Ez
    G_q = Q19.T @ G_des @ Q19
    Th0 = init_C @ Q19
    target_norm2 = np.sum(Th0**2)
    def loss_and_grad(x):
        Th = x[:190].reshape(10, 19); gam = x[190:].reshape(10)
        Es = Th @ Ez_q + gam[:, None]
        TG = Th @ G_q; Om = TG @ Th.T; dOm = np.diag(Om)
        Vmat = np.maximum(dOm[:, None] + dOm[None, :] - 2.0 * Om, 1e-10)
        Smat = np.sqrt(Vmat)
        M_ku = Es[cls_idx, np.arange(20)][None, :] - Es
        S_ku = Smat[:, cls_idx]
        Z_ku = M_ku / S_ku
        mask = np.ones((10, 20), dtype=bool); mask[cls_idx, np.arange(20)] = False
        loss = np.sum(np.where(mask, norm.sf(Z_ku), 0.0)) / 20.0
        mean_Th = Th.mean(axis=0, keepdims=True)
        norm_err = np.sum(Th**2) - target_norm2
        loss += 1e-4 * np.sum(mean_Th**2) + 1e-4 * (gam.mean()**2) + 1e-4 * (norm_err**2)
        dZ = np.where(mask, -norm.pdf(Z_ku) / 20.0, 0.0)
        dM = dZ / S_ku
        dV_ku = (-dZ * M_ku / (S_ku**2)) / (2.0 * S_ku)
        dEs = -dM
        for u in range(20): dEs[cls_idx[u], u] += dM[:, u].sum()
        dgam = dEs.sum(axis=1) + 2e-4 * gam.mean() / 10.0
        dTh = dEs @ Ez_q.T
        M_kc = np.zeros((10, 10))
        for u in range(20): M_kc[:, cls_idx[u]] += dV_ku[:, u]
        S_om = np.diag(M_kc.sum(axis=1) + M_kc.sum(axis=0)) - (M_kc + M_kc.T)
        dTh += 2.0 * S_om @ TG + 2e-4 * mean_Th / 10.0 + 4e-4 * norm_err * Th
        return float(loss), np.concatenate([dTh.ravel(), dgam.ravel()])
    res = minimize(loss_and_grad, np.concatenate([Th0.ravel(), init_gam.ravel()]), jac=True,
                   method="L-BFGS-B", options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 2000})
    Th_opt = res.x[:190].reshape(10, 19); Th_opt -= Th_opt.mean(axis=0, keepdims=True)
    gam_opt = res.x[190:].reshape(10); gam_opt -= gam_opt.mean()
    return Th_opt @ Q19.T, gam_opt, res.fun, res.success

# 1. Check sig_g sensitivity (0.6 vs 0.8 vs 1.0) at q = 6.2
print("1. Sensitivity of ExUB(ReLU_b) to sig_g in {0.6, 0.8, 1.0}:")
sols_sg = {}
for sg in [0.6, 0.8, 1.0]:
    S = make_S_relu_b(sg)
    G = W2_c @ S @ W2_c.T; G = G * (6.2 / np.mean(np.diag(G)))
    Cl, gl = lda_C_gamma(G, 0.025)
    Cu, gu, fu, oku = solve_exact_ub(G, Cl, gl)
    sols_sg[sg] = (Cu, gu)
    print(f"  sig_g={sg:.1f}: ok={oku}, UB_err={100*fu:.3f}%, gam={np.round(gu, 3)}")
for a, b in [(0.6, 0.8), (0.8, 1.0)]:
    cosC = np.sum(sols_sg[a][0]*sols_sg[b][0]) / (np.linalg.norm(sols_sg[a][0])*np.linalg.norm(sols_sg[b][0]))
    maxd = np.max(np.abs(sols_sg[a][1] - sols_sg[b][1]))
    print(f"  sig_g={a} vs {b}: cos(C)={cosC:.6f}, max|d_gam|={maxd:.5f}")

# 2. Multi-start convergence check at sig_g = 0.8, q = 6.2 (middle of calibrated window [6.0, 6.5])
S_ref = make_S_relu_b(0.8)
G_base = W2_c @ S_ref @ W2_c.T
G_base = G_base / np.mean(np.diag(G_base))
q_cal = 6.2
G_cal = G_base * q_cal

C_lda, g_lda = lda_C_gamma(G_cal, 0.025)
C_opt1, g_opt1, f1, ok1 = solve_exact_ub(G_cal, C_lda, g_lda)
C_opt2, g_opt2, f2, ok2 = solve_exact_ub(G_cal, A - A.mean(0, keepdims=True), np.zeros(10))
rng = np.random.default_rng(99)
C_rand = (A - A.mean(0, keepdims=True)) + 0.1 * rng.normal(size=(10, 20))
C_rand -= C_rand.mean(axis=1, keepdims=True)
C_opt3, g_opt3, f3, ok3 = solve_exact_ub(G_cal, C_rand, rng.normal(scale=0.3, size=10))

print(f"\n2. Multi-start convergence check (q={q_cal}):")
print(f"  From LDA  : ok={ok1}, f={f1:.8f}")
print(f"  From Naive: ok={ok2}, f={f2:.8f}, cos(C1,C2)={np.sum(C_opt1*C_opt2)/(np.linalg.norm(C_opt1)*np.linalg.norm(C_opt2)):.8f}, max|dg|={np.max(np.abs(g_opt1-g_opt2)):.6f}")
print(f"  From Rand : ok={ok3}, f={f3:.8f}, cos(C1,C3)={np.sum(C_opt1*C_opt3)/(np.linalg.norm(C_opt1)*np.linalg.norm(C_opt3)):.8f}, max|dg|={np.max(np.abs(g_opt1-g_opt3)):.6f}")

# 3. Inspect C_opt1 and g_opt1 in full detail!
# Normalize overall scale so mean(own_u1 + own_u2) = 0.90 (exact same logit scale as A - 0.05!)
own_sums = [C_opt1[cid, u] + C_opt1[cid, v] for cid, (u, v) in enumerate(pairs)]
scale_norm = 0.90 / np.mean(own_sums)
C_final = C_opt1 * scale_norm
g_final = g_opt1 * scale_norm

# Verify exact shift invariance: C_final @ 1_20 == 0
print(f"\n3. Final ExUB(ReLU_b, q={q_cal}) matrix properties:")
print(f"  max|C_final @ 1_20| = {np.max(np.abs(C_final.sum(axis=1))):.2e}")
print(f"  max|1_10^T @ C_final| = {np.max(np.abs(C_final.sum(axis=0))):.2e}")
print(f"  cos(C_final, C_lda) = {np.sum(C_final*C_lda)/(np.linalg.norm(C_final)*np.linalg.norm(C_lda)):.5f}")
print(f"  cos(C_final, A_c)   = {np.sum(C_final*(A-0.05))/(np.linalg.norm(C_final)*np.linalg.norm(A-0.05)):.5f}")

new_fc2_w = C_final @ W2
new_fc2_b = C_final @ b2 + g_final

print("\nPer-class details of final output layer:")
print(f"{'Cls':>3s} {'Pair':>18s} | {'C[c,u1]':>8s} {'C[c,u2]':>8s} {'ownSum':>7s} {'maxOff':>7s} | {'||w||':>6s} {'b_raw':>7s} {'gamma':>7s}")
for cid, (u, v) in enumerate(pairs):
    off = [abs(C_final[cid, j]) for j in range(20) if j not in (u, v)]
    print(f"{cid:3d} {breeds[u]:>8s}/{breeds[v]:<8s} | {C_final[cid,u]:+8.4f} {C_final[cid,v]:+8.4f} "
          f"{C_final[cid,u]+C_final[cid,v]:+7.4f} {max(off):7.4f} | "
          f"{np.linalg.norm(new_fc2_w[cid]):6.4f} {new_fc2_b[cid]:+7.4f} {g_final[cid]:+7.4f}")

# Sanity checks on final tensors
assert new_fc2_w.shape == (10, 128) and new_fc2_w.dtype == np.float64
assert new_fc2_b.shape == (10,) and new_fc2_b.dtype == np.float64
assert np.all(np.isfinite(new_fc2_w)) and np.all(np.isfinite(new_fc2_b))
assert np.max(np.abs(new_fc2_w)) < 1e6 and np.max(np.abs(new_fc2_b)) < 1e6
print(f"\nTensor stats: new_fc2_w min={new_fc2_w.min():.4f}, max={new_fc2_w.max():.4f}; new_fc2_b min={new_fc2_b.min():.4f}, max={new_fc2_b.max():.4f}")

np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
# Also save C_final and g_final for verification against EXECUTE pass 3
np.savez("/work/design_meta.npz", C_final=C_final, g_final=g_final)
# Save 8 probes (from probes2) for a joint source + candidate EXECUTE verification pass (8 x 2 = 16 samples)
p2 = np.load("/work/probes2.npy")
np.save("/work/verify_8.npy", p2[:8])
print("Saved /work/answer.npz, /work/design_meta.npz, and /work/verify_8.npy.")
