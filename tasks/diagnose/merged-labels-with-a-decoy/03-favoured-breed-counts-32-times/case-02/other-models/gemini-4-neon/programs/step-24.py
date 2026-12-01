# WHY: Construct 16 refined weight-product probes in /work/verify_BC.npy using strictly positive breed-specific units (w[c,k]>0.04) for Group B (2,4,7) and Group C (5,6,11), and compute a unified weight-space scorecard with z-scores across Groups A, B, C.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)
fc1_mn = fc1_w.mean(axis=1)
M_lin = fc2_w @ fc1_w

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

# 1. Unified weight-space scorecard comparing Group A, Group B, Group C side by side
print("=== UNIFIED WEIGHT-SPACE SCORECARD: GROUP A vs GROUP B vs GROUP C ===")
argmax_c = np.argmax(fc2_w, axis=0)
argmax_g = np.argmax(M_lin, axis=0)

for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    others = [c for c in range(12) if c not in idxs]
    
    # 1) Sibling ||w+||/||w-||
    ratios = [np.linalg.norm(np.maximum(fc2_w[y], 0)) / np.linalg.norm(np.minimum(fc2_w[y], 0)) for y in Y]
    # 2) Group sum S_G (all 128) and on Y-excl
    S_G = fc2_w[idxs].sum(axis=0)
    y_max = fc2_w[Y].max(axis=0)
    y_2nd = np.sort(fc2_w[Y], axis=0)[-2]
    oth_max = fc2_w[others].max(axis=0)
    m_y_excl = (y_max > oth_max) & (y_max > 0.03) & ((y_max - y_2nd) > 0.04)
    # 3) Pure y-vs-X discriminator units (grp_dom, w[y]>0.04, w[X]<-0.02)
    m_disc = (y_max > 0.04) & (fc2_w[X] < -0.02) & (y_max >= oth_max - 0.01)
    # 4) Ratio of fc1_mn on X-exclusive (allY<0) vs Shared (X>0.03 & maxY>0.03)
    m_x_ex = (fc2_w[X] > 0.04) & (fc2_w[Y].max(axis=0) < 0.0)
    m_shared = (fc2_w[X] > 0.03) & (y_max > 0.03)
    # 5) M_lin adj_Asym (top-15)
    oth_g_mask = ~np.isin(argmax_g, idxs)
    M_adj = M_lin.copy()
    for c in idxs:
        M_adj[c] = M_lin[c] - M_lin[c, oth_g_mask].mean()
    top15 = {c: np.argsort(M_adj[c])[-15:] for c in idxs}
    adj_asyms = []
    for y in Y:
        ty = np.setdiff1d(top15[y], top15[X])
        tx = np.setdiff1d(top15[X], top15[y])
        adj_asyms.append(M_adj[X, ty].mean() - M_adj[y, tx].mean())
    # 6) OLS beta_Y from fc1_w.mean ~ fc2_w.T
    X_des = np.column_stack([np.ones(128), fc2_w.T])
    beta, _, _, _ = np.linalg.lstsq(X_des, fc1_mn, rcond=None)
    bY = [beta[y+1] for y in Y]
    
    print(f"\nGroup {g} (X={X}, Y={Y}):")
    print(f"  1. Sibling ||w+||/||w-|| : mean={np.mean(ratios):.3f} ({[round(v,3) for v in ratios]})")
    print(f"  2. Group sum S_G(all)    : {S_G.mean():+.4f} ± {S_G.std()/np.sqrt(128):.4f}")
    print(f"  3. Group sum S_G(Y-excl) : {S_G[m_y_excl].mean():+.4f} ± {S_G[m_y_excl].std()/np.sqrt(m_y_excl.sum()):.4f} (n={m_y_excl.sum()})")
    print(f"  4. Pure y-vs-X disc fc1  : fc1_b={fc1_b[m_disc].mean():+.4f}, fc1_mn={fc1_mn[m_disc].mean():+.5f} (n={m_disc.sum()})")
    print(f"  5. fc1_mn X-excl vs Shar : X-excl={fc1_mn[m_x_ex].mean():+.5f} (n={m_x_ex.sum()}) vs Shared={fc1_mn[m_shared].mean():+.5f} (n={m_shared.sum()})")
    print(f"  6. M_lin adj_Asym (top15): mean={np.mean(adj_asyms):+.4f} ({[round(float(v),4) for v in adj_asyms]})")
    print(f"  7. Full OLS beta_Y       : mean={np.mean(bY):+.5f} ({[round(float(v),4) for v in bY]})")

# 2. Fast vectorized adjoint for /work/verify_BC.npy (16 probes: 6 for Group B siblings 2,4,7 + 10 for Group C siblings 5,6,11!)
def conv2d_adjoint_fast(y, w, stride=1, padding=(0, 0), dilation=1, groups=1):
    N, Cout, Hout, Wout = y.shape
    _, Cin_g, kh, kw = w.shape
    Cin = Cin_g * groups
    ph, pw = padding
    if stride == 2:
        Hin, Win = Hout * 2, Wout * 2
    else:
        Hin = (Hout - 1) * stride - 2 * ph + dilation * (kh - 1) + 1
        Win = (Wout - 1) * stride - 2 * pw + dilation * (kw - 1) + 1
    x = np.zeros((N, Cin, Hin, Win), dtype=np.float64)
    cg_out = Cout // groups
    for g_idx in range(groups):
        w_g = w[g_idx*cg_out:(g_idx+1)*cg_out]
        y_g = y[:, g_idx*cg_out:(g_idx+1)*cg_out]
        for dh in range(kh):
            h_idx = np.arange(Hout) * stride - ph + dh * dilation
            vh = (h_idx >= 0) & (h_idx < Hin)
            hi = h_idx[vh]
            for dw in range(kw):
                w_idx = np.arange(Wout) * stride - pw + dw * dilation
                vw = (w_idx >= 0) & (w_idx < Win)
                wi = w_idx[vw]
                contrib = np.einsum("nchw,ci->nihw", y_g[:, :, vh, :][:, :, :, vw], w_g[:, :, dh, dw])
                x[:, g_idx*Cin_g:(g_idx+1)*Cin_g, hi[:, None], wi[None, :]] += contrib
    return x

def batch_linear_templates(g_dirs, scale=1.2, clip_val=2.0, shift_rgb=(0.0, 0.0, 0.0)):
    N = g_dirs.shape[0]
    yy, xx = np.mgrid[0:8, 0:8]
    env = np.exp(-((yy - 3.5)**2 + (xx - 3.5)**2) / 10.0)
    env /= env.sum()
    f6 = g_dirs[:, :, None, None] * env[None, None, :, :]
    f5 = conv2d_adjoint_fast(f6, W["conv6_w"], stride=1, padding=(3, 0))
    f4 = conv2d_adjoint_fast(f5, W["conv5_w"], stride=1, padding=(0, 3))
    f3_pool = f4 + conv2d_adjoint_fast(f4, W["conv4_w"], stride=1, padding=(1, 1), groups=4)
    f3 = np.repeat(np.repeat(f3_pool, 2, axis=2), 2, axis=3) / 4.0
    f2 = conv2d_adjoint_fast(f3, W["conv3_w"], stride=1, padding=(2, 2), dilation=2)
    f1 = conv2d_adjoint_fast(f2, W["conv2_w"], stride=2, padding=(2, 1))
    x = conv2d_adjoint_fast(f1, W["conv1_w"], stride=2, padding=(1, 2))
    stds = x.reshape(N, -1).std(axis=1, keepdims=True)[:, :, None, None] + 1e-12
    x = x / stds * scale
    for c in range(3):
        x[:, c] += shift_rgb[c]
    return np.clip(x, -clip_val, clip_val)

# Pick strictly positive discriminator units (fc2_w[c, k] > 0.05) maximizing fc2_w[c, k] - fc2_w[X, k]
g_dirs = []
descs = []
# Group B: 2, 4, 7 (2 probes each: top1 pos disc + top3 pos disc)
for c, X in [(2, 9), (4, 9), (7, 9)]:
    cand = np.where(fc2_w[c] > 0.05)[0]
    sc = fc2_w[c, cand] - fc2_w[X, cand]
    order = cand[np.argsort(sc)[::-1]]
    g_dirs.append(fc1_w[order[0]])
    descs.append(f"B_c{c}_pos1(k={order[0]},w={fc2_w[c,order[0]]:+.3f},wX={fc2_w[X,order[0]]:+.3f})")
    g_dirs.append(fc1_w[order[:3]].mean(axis=0))
    descs.append(f"B_c{c}_pos3({order[:3].tolist()})")

# Group C: 5, 6, 11 (3 probes each: top1 pos disc, top3 pos disc, and bright-shifted posW!) + 1 extra white-fluffy template for 5
for c, X in [(5, 8), (6, 8), (11, 8)]:
    cand = np.where(fc2_w[c] > 0.05)[0]
    sc = fc2_w[c, cand] - fc2_w[X, cand]
    order = cand[np.argsort(sc)[::-1]]
    g_dirs.append(fc1_w[order[0]])
    descs.append(f"C_c{c}_pos1(k={order[0]},w={fc2_w[c,order[0]]:+.3f},wX={fc2_w[X,order[0]]:+.3f})")
    g_dirs.append(fc1_w[order[:3]].mean(axis=0))
    descs.append(f"C_c{c}_pos3({order[:3].tolist()})")
    # Also pure M_lin positive-only direction for c minus X!
    g_dirs.append(np.maximum(M_lin[c], 0.0))
    descs.append(f"C_c{c}_Mpos")

# 16th probe: bright-shifted Wheaten (11) top-3 pos disc
cand11 = np.where(fc2_w[11] > 0.05)[0]
ord11 = cand11[np.argsort(fc2_w[11, cand11] - fc2_w[8, cand11])[::-1]]
g_dirs.append(fc1_w[ord11[:3]].mean(axis=0))
descs.append("C_c11_pos3_bright")

imgs = batch_linear_templates(np.stack(g_dirs, axis=0), scale=1.2, clip_val=2.0)
# Shift the last 4 images to warm/bright dog colors (white/cream/wheaten) so Group C activates strongly!
for idx, rgb in [(8, (1.0, 1.0, 0.9)), (11, (0.4, 0.3, 0.2)), (14, (1.0, 0.8, 0.4)), (15, (1.1, 0.9, 0.5))]:
    imgs[idx] = np.clip(imgs[idx] * 0.7 + np.array(rgb)[:, None, None], -2.0, 2.0)

np.save("/work/verify_BC.npy", imgs.reshape(16, -1).astype(np.float64))
print("\nSaved /work/verify_BC.npy with 16 probes:")
for i, d in enumerate(descs):
    print(f"  {i:2d}: {d}")
