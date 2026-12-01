# WHY: Diagnose the discrepancy in eval_in_world where Naive S scored above the world oracle, by inspecting L, a_10, res_cone, and per-breed union-bound errors vs independent-product accuracies.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
redirect = W['redirect'].astype(int)
R, T = redirect[:, 0], redirect[:, 1]
breeds = [
    "Bengal", "Birman", "Bombay", "BritShort", "EgypMau",
    "Ragdoll", "AmBulldog", "AmPitBull", "Basset", "Beagle",
    "EngCocker", "EngSetter", "Havanese", "Keeshond", "Leonberger",
    "MinPin", "Newfoundl", "Pomeranian", "Pug", "Yorkshire"
]

wc = fc2_w - fc2_w.mean(axis=0)
bc = fc2_b - fc2_b.mean()
S = 0.5 * (wc[R] + wc[T])
bS = 0.5 * (bc[R] + bc[T])
u_ones = np.ones(128) / np.sqrt(128)
P_u = np.eye(128) - np.outer(u_ones, u_ones)
p_ones = wc @ u_ones
wc_orth = wc - np.outer(p_ones, u_ones)

class_to_pair = np.zeros(20, dtype=int)
for k in range(10):
    class_to_pair[R[k]] = k; class_to_pair[T[k]] = k

def relu_cov(C):
    sd = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(sd, sd), -1.0, 1.0)
    theta = np.arccos(rho)
    K = (np.sin(theta) + (np.pi - theta) * rho - 1.0) / (2.0 * np.pi)
    return np.outer(sd, sd) * K

C1 = fc1_w @ fc1_w.T
Sig_rc1 = relu_cov(C1); Sig_rc1 *= 128.0 / np.trace(Sig_rc1)

# Inspect World I (tau=12) and World RC1 (tau=2.5)!
for wname, Sig_true, tau_true in [("World I (t=12)", np.eye(128), 12.0), ("World RC1 (t=2.5)", Sig_rc1, 2.5)]:
    print(f"\n================ {wname} ================")
    S_o = P_u @ Sig_true @ P_u
    G20 = wc_orth @ S_o @ wc_orth.T
    evals, evecs = np.linalg.eigh(G20)
    idx = np.argsort(evals)[::-1][:19]
    X = evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 1e-12))[None, :]
    X_pinv = np.linalg.pinv(X)

    q_s = np.sum(X**2, axis=1); q_sc = q_s - q_s.mean()
    kap = -2.0 * np.dot(p_ones, q_sc) / np.dot(q_sc, q_sc)
    s_bar = tau_true / kap
    q_orig = -0.5 * q_s
    res_cone = p_ones - kap * (q_orig - q_orig.mean())
    print(f"kap={kap:.4f}, s_bar={s_bar:.3f}, std(s_bar*p_ones)={np.std(s_bar*p_ones):.3f}, std(s_bar*res_cone)={np.std(s_bar*res_cone):.3f}, std(bc)={np.std(bc):.3f}")

    # Wait! CHECK what Naive S's a_10 actually is vs Oracle's b!
    V0 = 0.5 * (X[R] + X[T])
    b0 = -0.5 * np.sum(V0**2, axis=1); b0 -= b0.mean()
    a_naive = S @ u_ones
    print("\nPer-pair comparison of bias in logit units (tau_true * b0 vs s_bar * (S @ u_ones) vs s_bar * (S @ u_ones + kap*db_lda)):")
    db_lda = b0 - 0.5 * (q_orig[R] + q_orig[T]); db_lda -= db_lda.mean()
    for k in range(10):
        print(f"  p{k} ({breeds[R[k]]:10s}/{breeds[T[k]]:10s}): ideal(tau*b0)={tau_true*b0[k]:+.3f} | naive(s*a_S)={s_bar*a_naive[k]:+.3f} | S+lda_cone={s_bar*(a_naive[k]+kap*db_lda[k]):+.3f} | diff(naive-ideal)={s_bar*a_naive[k]-tau_true*b0[k]:+.3f}")

    # Evaluate EXACTLY in (X, V, b) space WITHOUT res_cone noise vs WITH res_cone noise!
    def eval_Vb(V, b_eff, name):
        L = tau_true * (X @ V.T) + b_eff[None, :]
        v2 = np.sum(V**2, axis=1)
        D = np.sqrt(np.maximum(tau_true * (v2[:, None] + v2[None, :] - 2 * (V @ V.T)), 1e-12))
        acc_c = np.zeros(20); ub_c = np.zeros(20)
        for c in range(20):
            k = class_to_pair[c]
            z = -(L[c, k] - L[c, :]) / D[k, :]; z[k] = -1e9
            pe = ndtr(z); pe[k] = 0.0
            ub_c[c] = np.sum(pe); acc_c[c] = np.prod(1.0 - pe) * 100.0
        print(f"  {name:36s}: R_acc={acc_c[R].mean():5.2f}%, T_acc={acc_c[T].mean():5.2f}%, avg={(acc_c.mean()):5.2f}% | ub_R={ub_c[R].mean():.3f}, ub_T={ub_c[T].mean():.3f}, ub_avg={ub_c.mean():.3f}")

    # 1. Pure ideal (NO res_cone):
    eval_Vb(V0, np.zeros(10), "V0, b=0 (pure ideal)")
    eval_Vb(V0, tau_true * b0, "V0, b=tau*b0 (pure ideal LDA)")
    eval_Vb(V0, tau_true * 0.5 * (q_orig[R] + q_orig[T]), "V0, b=tau*avg(q_orig) (pure naive)")
    # 2. WITH res_cone and bc:
    eval_Vb(V0, s_bar * a_naive + bS, "V0, naive S + bS (WITH res_cone)")
    eval_Vb(V0, s_bar * (a_naive + kap * db_lda) + bS, "V0, S + lda_cone + bS (WITH res_cone)")

    # Check WHY naive beat ideal in World I! Look at the ORIGINAL 20-class classifier's b_eff!
    # WAIT A SECOND! Look at the formula for Naive S's bias above:
    #   tau_true * 0.5 * (q_orig[R] + q_orig[T])  vs  tau_true * b0!
    # CHECK WHICH ONE HAS HIGHER ACCURACY!!
