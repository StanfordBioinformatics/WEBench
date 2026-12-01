# WHY: Numerically evaluate the scalar AdamW trajectory for decaying gradients, and compare fc1_w, fc1_b, and fc2_w statistics across unaffected-, target-, and suppressed-selective neurons to quantify damage in both fc2 and fc1.
import numpy as np

print("=== 1. Numerical analysis of scalar PyTorch AdamW (392 steps, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8) ===")
def adamw_disp(g_seq, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=5e-4, w0=0.0):
    m = 0.0
    v = 0.0
    w = w0
    for t, g in enumerate(g_seq, 1):
        w *= (1.0 - lr * wd)
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        m_hat = m / (1.0 - b1**t)
        v_hat = v / (1.0 - b2**t)
        w -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return w - w0

T = 392
t = np.arange(T)
print("Deterministic exponential decay g_t = g0 * exp(-t / tau):")
for tau in [10, 20, 30, 50, 80, 120, 200, 500, 1e9]:
    d_hi = adamw_disp(0.05 * np.exp(-t / tau))
    d_lo = adamw_disp(1e-4 * np.exp(-t / tau))
    print(f"  tau={tau:6.0f}: disp(g0=5e-2) = {d_hi:+.4f}, disp(g0=1e-4) = {d_lo:+.4f}")

print("\nTwo-regime decay: early fast decay (from breed s) + slow floor (from other breeds):")
for ratio in [0.0, 0.01, 0.05, 0.1, 0.2]:
    g = 0.05 * (np.exp(-t / 25.0) + ratio * np.exp(-t / 150.0))
    print(f"  floor/peak={ratio:.2f}: disp = {adamw_disp(g):+.4f}")

print("\n=== 2. Check fc1_w and fc1_b differences by neuron selectivity ===")
fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

# Center each class row of fc2_w (subtract its mean) so we can see relative selectivity per neuron
fc2_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)
# Also standardize each class row
fc2_zs = fc2_rc / fc2_rc.std(axis=1, keepdims=True)

# Assign each neuron to its max z-score class
top_cls = np.argmax(fc2_zs, axis=0)
rn_all = np.linalg.norm(fc1_w, axis=1)
rn_in12 = np.linalg.norm(fc1_w @ Uc6[:, :12], axis=1)
rn_out12 = np.linalg.norm(fc1_w - (fc1_w @ Uc6[:, :12]) @ Uc6[:, :12].T, axis=1)
rm = fc1_w.mean(axis=1)

print("Per-top-zscore-class neuron counts and fc1 stats:")
print(f"{'cls':>4s} {'cnt':>4s} {'mean_b1':>8s} {'|fc1_r|':>8s} {'|in_c6|':>8s} {'|out_c6|':>8s} {'fc1_rm':>8s} {'fc2_raw':>8s} {'fc2_3T':>8s} {'fc2_6T':>8s}")
for c in range(12):
    mask = (top_cls == c)
    cnt = mask.sum()
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    if cnt > 0:
        print(f"{c:3d}{tag} {cnt:4d} {fc1_b[mask].mean():+8.4f} {rn_all[mask].mean():8.4f} {rn_in12[mask].mean():8.4f} "
              f"{rn_out12[mask].mean():8.4f} {rm[mask].mean():+8.4f} {fc2_w[c, mask].mean():+8.4f} {fc2_w[3, mask].mean():+8.4f} {fc2_w[6, mask].mean():+8.4f}")

print("\n=== 3. Check if fc1_w @ Uc6[:, :12] vs fc2_w @ fc1_w reveals collapsed directions ===")
# Look at P = fc2_w @ fc1_w (12 x 128), and P_c6 = P @ Uc6[:, :12] (12 x 12)
P = fc2_w @ fc1_w
P_c6 = P @ Uc6[:, :12]
print("Singular values of P (12x128):", np.round(np.linalg.svd(P, compute_uv=False), 4))
print("Singular values of P_c6 (12x12):", np.round(np.linalg.svd(P_c6, compute_uv=False), 4))

# Look at the centered P (subtract mean across 12 classes, or mean across U/G1/G2)
P_cent = P - P.mean(axis=0, keepdims=True)
Up, Sp, Vtp = np.linalg.svd(P_cent, full_matrices=False)
print("Singular values of class-centered P:", np.round(Sp, 4))
print("Left SVs of class-centered P (last 5 = weakest directions, sv 6..10):")
print("cls  " + " ".join(f"  sv{k:2d}" for k in range(11)))
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"{i:2d}{tag} " + " ".join(f"{Up[i,k]:+6.3f}" for k in range(11)))

print("\n=== 4. Check within-group contrasts in fc2_w and P = fc2_w @ fc1_w ===")
# For each group G1={2,3,8,10}, G2={5,6,9,11}, U={0,1,4,7}, compute the 4x4 centered Gram matrix and its 3 nonzero SVs
for name, idxs in [("Unaffected {0,1,4,7}", U_idx), ("Group 1 {2,3,8,10}", [2,3,8,10]), ("Group 2 {5,6,9,11}", [5,6,9,11])]:
    W_sub = fc2_w[idxs]
    W_sub_c = W_sub - W_sub.mean(axis=0, keepdims=True)
    uw, sw, _ = np.linalg.svd(W_sub_c, full_matrices=False)
    P_sub = P[idxs]
    P_sub_c = P_sub - P_sub.mean(axis=0, keepdims=True)
    up, sp, _ = np.linalg.svd(P_sub_c, full_matrices=False)
    print(f"\n{name}:")
    print("  fc2_w within-group SVs:", np.round(sw[:3], 4))
    for k in range(3):
        print(f"    w_sv{k}: " + " ".join(f"{idxs[m]}:{uw[m,k]:+.3f}" for m in range(4)))
    print("  P=fc2@fc1 within-group SVs:", np.round(sp[:3], 4))
    for k in range(3):
        print(f"    P_sv{k}: " + " ".join(f"{idxs[m]}:{up[m,k]:+.3f}" for m in range(4)))
