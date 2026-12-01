# WHY: Test the quadratic-bias hypothesis orthogonal to the ones vector, interpret the top singular vectors of fc2_wc and fc1_w across the 20 breeds, and inspect conv1..conv6 + attn_q weight structure.
import numpy as np

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

# 1. Rigorous check of quadratic bias orthogonal to ones and u_mean
u1 = np.ones(128) / np.sqrt(128)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
wc_par = (fc2_wc @ u1)[:, None] * u1[None, :]
wc_perp = fc2_wc - wc_par

proj_1 = fc2_wc @ u1          # centered projection onto ones/sqrt(128)
norm2_perp = np.sum(wc_perp**2, axis=1)
norm2_perp_G = np.sum((wc_perp @ fc1_w)**2, axis=1)

print("--- Quadratic bias check (STRICTLY orthogonal to 1) ---")
for name, x in [("||wc_perp||^2", norm2_perp), ("||wc_perp @ fc1_w||^2", norm2_perp_G)]:
    r = np.corrcoef(x, proj_1)[0, 1]
    A = np.column_stack([x, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, proj_1, rcond=None)
    pred = A @ coef
    r2 = 1 - np.var(proj_1 - pred) / np.var(proj_1)
    # Also check correlation with fc2_b
    rb = np.corrcoef(x, fc2_b)[0, 1]
    print(f"  {name:22s} vs wc.u1: corr={r:+.4f}, R^2={r2:.4f}, slope={coef[0]:+.4f} | vs fc2_b: corr={rb:+.4f}")

# Check in which direction d in R^128 is (fc2_wc @ d) MOST correlated with ||wc_perp||^2 (Wait: that's 20 pts in 128D, so check within span of fc1_b, ones, u_mean, and top/bottom SVs of fc1_w!)
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
print("\nCompare wc @ d vs ||wc_perp||^2 for candidate mean-h directions d:")
# Candidate directions for mean(h):
# (a) ones
# (b) relu(fc1_b)
# (c) relu(fc1_w @ ones + fc1_b)  -- wait: fc1_w @ ones is a weight-only vector (row sums of fc1_w)!
# (d) row norms of fc1_w (if g is isotropic, std of pre-relu z1_j is ||fc1_w[j]||, so E[relu(z1_j)] ~ ||fc1_w[j]|| / sqrt(2*pi) + fc1_b[j]/2!)
# (e) conv6_b positive part mapped through fc1_w!
fc1_row_norms = np.linalg.norm(fc1_w, axis=1)
cands = {
    "ones": np.ones(128),
    "fc1_row_norms": fc1_row_norms,
    "fc1_row_norms/sqrt(2pi) + 0.5*fc1_b": fc1_row_norms / np.sqrt(2*np.pi) + 0.5 * fc1_b,
    "relu(fc1_b)": np.maximum(0, fc1_b),
    "-w_mean": -fc2_w.mean(axis=0),
}
for name, d in cands.items():
    du = d / np.linalg.norm(d)
    wc_p = fc2_wc - (fc2_wc @ du)[:, None] * du[None, :]
    n2_p = np.sum(wc_p**2, axis=1)
    n2_pG = np.sum((wc_p @ fc1_w)**2, axis=1)
    y = fc2_wc @ du
    print(f"  d={name:36s}: corr(wc.d, ||wc_p||^2)={np.corrcoef(y, n2_p)[0,1]:+.4f}, corr(wc.d, ||wc_p@fc1||^2)={np.corrcoef(y, n2_pG)[0,1]:+.4f}, cos(d, -w_mean)={du @ (-fc2_w.mean(axis=0)/np.linalg.norm(fc2_w.mean(axis=0))):+.4f}")

# 2. Interpret the top 10 singular vectors of fc2_wc
U2, S2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
print("\n--- Top 10 singular vectors of fc2_wc (what breeds they separate) ---")
for k in range(10):
    u = U2[:, k]
    hi = np.argsort(-u)[:5]
    lo = np.argsort(u)[:5]
    # How much of Vt2[k] lies in top 8 SVs of fc1_w?
    in_top8 = np.sum((Vt2[k] @ U1[:, :8])**2)
    hi_s = ", ".join(f"{i}:{breeds[i][:10]}({u[i]:+.2f})" for i in hi)
    lo_s = ", ".join(f"{i}:{breeds[i][:10]}({u[i]:+.2f})" for i in lo)
    print(f"  SV{k} (s={S2[k]:.3f}, top8_fc1={in_top8:.2f}):")
    print(f"     +: {hi_s}")
    print(f"     -: {lo_s}")

# 3. Check conv1 RGB color structure and conv1..conv6 effective gains
conv1_w = W['conv1_w']  # (32, 3, 3, 5)
# Per-channel spatial sum (DC color sensitivity of each conv1 filter)
dc1 = conv1_w.sum(axis=(2, 3))  # (32, 3)
dc1_norm = np.linalg.norm(dc1, axis=1)
tot1_norm = np.linalg.norm(conv1_w.reshape(32, -1), axis=1)
print("\n--- conv1 filter DC (color) vs AC (edge/texture) energy ---")
print(f"  mean DC/total norm ratio: {np.mean(dc1_norm / (tot1_norm * np.sqrt(15))):.3f}")
# Wait: L2 norm of DC component is ||sum|| / sqrt(kh*kw)
dc_energy_frac = (dc1_norm**2 / 15.0) / (tot1_norm**2)
print(f"  DC energy fraction of conv1 filters: min={dc_energy_frac.min():.3f}, med={np.median(dc_energy_frac):.3f}, max={dc_energy_frac.max():.3f}, >0.5: {np.sum(dc_energy_frac>0.5)}/32")

# 4. Check spectral norms and Frobenius norms of conv1..conv6 (to understand BN-folded scale)
print("\n--- Per-layer channel weight norms and biases (BN-folded trunk) ---")
for name in ['conv1', 'conv2', 'conv3', 'conv4', 'conv5', 'conv6']:
    w = W[name + '_w']
    b = W[name + '_b']
    out_c = w.shape[0]
    rn = np.linalg.norm(w.reshape(out_c, -1), axis=1)
    # Sum of weights per output channel (DC gain)
    ws = w.reshape(out_c, -1).sum(axis=1)
    print(f"  {name}: out_c={out_c:3d}, fan_in={w.size//out_c:4d}, row_norm=[{rn.min():.3f}, med={np.median(rn):.3f}, {rn.max():.3f}], b=[{b.min():+.2f}, med={np.median(b):+.2f}, {b.max():+.2f}], row_sum=[{ws.min():+.2f}, med={np.median(ws):+.2f}, {ws.max():+.2f}]")

# 5. Check attn_q alignment with conv6_b and fc1_w
attn_q = W['attn_q']
conv6_b = W['conv6_b']
print(f"\nattn_q: norm={np.linalg.norm(attn_q):.4f}, cos(attn_q, ones)={attn_q.sum()/(np.sqrt(128)*np.linalg.norm(attn_q)):+.4f}, cos(attn_q, conv6_b)={attn_q@conv6_b/(np.linalg.norm(attn_q)*np.linalg.norm(conv6_b)):+.4f}")
