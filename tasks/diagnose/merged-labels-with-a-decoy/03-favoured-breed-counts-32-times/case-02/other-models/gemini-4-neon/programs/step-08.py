# WHY: Analyze M_lin = fc2_w @ fc1_w across the 128 frozen trunk channels and construct 16 linearized weight-product template probes in /work/probes_2.npy for Pass 2 EXECUTE.
import numpy as np
from scipy.signal import correlate2d

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)
attn_q = W["attn_q"] # (128,)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

# 1. Analyze M_lin = fc2_w @ fc1_w (12 x 128 in frozen trunk g-space!)
M_lin = fc2_w @ fc1_w  # (12, 128)
argmax_g = np.argmax(M_lin, axis=0)
argmin_g = np.argmin(M_lin, axis=0)

print("=== M_lin = fc2_w @ fc1_w (12 x 128 FROZEN TRUNK CHANNELS) ===")
print(f"{'Grp':3s} {'ID':>2s} {'#argmax':>8s} {'#argmin':>8s} {'mean':>9s} {'||M+||':>8s} {'||M-||':>8s} {'ratio':>7s} {'sum+':>8s} {'sum-':>8s} {'mean(attn|top)':>15s}")
for g, idxs in groups.items():
    for c in idxs:
        r = M_lin[c]
        mp = np.linalg.norm(np.maximum(r, 0))
        mn = np.linalg.norm(np.minimum(r, 0))
        m = (argmax_g == c)
        aq = attn_q[m].mean() if m.any() else np.nan
        print(f"{g:3s} {c:2d} {m.sum():8d} {(argmin_g==c).sum():8d} {r.mean():+9.5f} {mp:8.4f} {mn:8.4f} {mp/mn:7.3f} {r[r>0].sum():+8.3f} {r[r<0].sum():+8.3f} {aq:+15.5f}")
    print("-" * 100)

# 2. Same sibling-exclusive test in FROZEN TRUNK g-space using M_lin!
print("\n=== M_lin SIBLING-EXCLUSIVE TRUNK CHANNELS (defined using ONLY Y = G \\ {X}) ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    others = [c for c in range(12) if c not in idxs]
    Y_m = M_lin[Y]
    y_max = Y_m.max(axis=0)
    y_arg = np.argmax(Y_m, axis=0)
    oth_max = M_lin[others].max(axis=0)
    mask = (y_max > oth_max) & (y_max > 0.05)
    print(f"\nGroup {g}: X={X}, Y={Y} (Y-dom trunk channels: {mask.sum()})")
    if mask.any():
        print(f"  ALL Y_dom: mean(M[X])={M_lin[X, mask].mean():+.4f}  mean(y_max)={y_max[mask].mean():+.4f}  #(M[X]>y_max)={(M_lin[X, mask]>y_max[mask]).sum()}/{mask.sum()}")
    for yi, y in enumerate(Y):
        m = mask & (y_arg == yi)
        if m.sum() == 0:
            print(f"    y={y:2d}: n=0")
            continue
        mx = M_lin[X, m]
        my = M_lin[y, m]
        mo = np.mean([M_lin[o, m].mean() for o in Y if o != y])
        print(f"    y={y:2d} (n={m.sum():2d}): M[y]={my.mean():+.4f}  M[X]={mx.mean():+.4f}  M[oth_Y]={mo:+.4f}  M[X]-M[y]={(mx-my).mean():+.4f}  #(M[X]>M[y])={(mx>my).sum():2d}/{m.sum():2d}")

# 3. Check fc1_w row-norm & fc1_b correlation with within-group contrast alpha_G = fc2_w[X] - mean(fc2_w[Y])
print("\n=== CORRELATION OF WITHIN-GROUP CONTRAST (w[X] - mean(w[Y])) WITH FC1 PROPERTIES ===")
fc1_mean = fc1_w.mean(axis=1)
fc1_norm = np.linalg.norm(fc1_w, axis=1)
fc1_pos = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg = np.minimum(fc1_w, 0).sum(axis=1)
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    alpha = fc2_w[X] - fc2_w[Y].mean(axis=0)
    print(f"  Group {g} (X={X}): ||alpha||={np.linalg.norm(alpha):.4f} mean(alpha)={alpha.mean():+.5f} | "
          f"corr(fc1_b)={np.corrcoef(alpha, fc1_b)[0,1]:+.4f} "
          f"corr(fc1_mn)={np.corrcoef(alpha, fc1_mean)[0,1]:+.4f} "
          f"corr(fc1_pos)={np.corrcoef(alpha, fc1_pos)[0,1]:+.4f} "
          f"corr(fc1_neg)={np.corrcoef(alpha, fc1_neg)[0,1]:+.4f}")

# 4. Pure linear adjoint (weight-operator transpose product) from g-space (128,) back to image space (3, 64, 64)
# Note: strictly linear product of weight tensors (no ReLUs, no biases, no forward pass on any input).
def conv2d_adjoint(y, w, stride=1, padding=(0, 0), dilation=1, groups=1):
    # y: (Cout, Hout, Wout), w: (Cout, Cin/groups, kh, kw)
    # Computes x = Conv^T(y) of exact matching input spatial shape
    Cout, Cin_g, kh, kw = w.shape
    Cin = Cin_g * groups
    _, Hout, Wout = y.shape
    ph, pw = padding
    Hin = (Hout - 1) * stride - 2 * ph + dilation * (kh - 1) + 1
    Win = (Wout - 1) * stride - 2 * pw + dilation * (kw - 1) + 1
    # Adjust for stride=2 even sizes (32->64, 16->32)
    if stride == 2:
        Hin = Hout * 2
        Win = Wout * 2
    x = np.zeros((Cin, Hin, Win), dtype=np.float64)
    cg_out = Cout // groups
    for g_idx in range(groups):
        for co in range(g_idx * cg_out, (g_idx + 1) * cg_out):
            y_co = y[co]  # (Hout, Wout)
            for ci_local in range(Cin_g):
                ci = g_idx * Cin_g + ci_local
                kern = w[co, ci_local]
                # Scatter-add via vectorized slicing over kernel taps
                for dh in range(kh):
                    for dw in range(kw):
                        val = kern[dh, dw]
                        if val == 0.0:
                            continue
                        # Forward: y[oh, ow] uses x[oh*stride - ph + dh*dilation, ow*stride - pw + dw*dilation]
                        h_idx = np.arange(Hout) * stride - ph + dh * dilation
                        w_idx = np.arange(Wout) * stride - pw + dw * dilation
                        vh = (h_idx >= 0) & (h_idx < Hin)
                        vw = (w_idx >= 0) & (w_idx < Win)
                        x[ci][np.ix_(h_idx[vh], w_idx[vw])] += val * y_co[np.ix_(vh, vw)]
    return x

def linear_weight_template(v_fc2):
    # v_fc2: (128,) direction in h-space -> contract through fc1_w^T, uniform spatial pool^T, conv6^T..conv1^T
    g_dir = fc1_w.T @ v_fc2  # (128,)
    # Place on 8x8 spatial grid (slightly center-weighted Gaussian envelope + uniform)
    yy, xx = np.mgrid[0:8, 0:8]
    env = np.exp(-((yy - 3.5)**2 + (xx - 3.5)**2) / 10.0)
    env /= env.sum()
    f6 = g_dir[:, None, None] * env[None, :, :]  # (128, 8, 8)
    f5 = conv2d_adjoint(f6, W["conv6_w"], stride=1, padding=(3, 0))
    f4 = conv2d_adjoint(f5, W["conv5_w"], stride=1, padding=(0, 3))
    # Residual conv4: (I + conv4)^T = I + conv4^T
    f3_pool = f4 + conv2d_adjoint(f4, W["conv4_w"], stride=1, padding=(1, 1), groups=4)
    # 2x2 pool adjoint: upsample 8x8 -> 16x16
    f3 = np.repeat(np.repeat(f3_pool, 2, axis=1), 2, axis=2) / 4.0
    f2 = conv2d_adjoint(f3, W["conv3_w"], stride=1, padding=(2, 2), dilation=2)
    f1 = conv2d_adjoint(f2, W["conv2_w"], stride=2, padding=(2, 1))
    x_img = conv2d_adjoint(f1, W["conv1_w"], stride=2, padding=(1, 2))
    # Normalize to std=1.2, clipped to [-2, +2]
    x_img = x_img / (x_img.std() + 1e-12) * 1.2
    return np.clip(x_img, -2.0, 2.0)

probes2 = []
descs2 = []
# 0..11: within-group contrast templates for all 12 breeds
for c in range(12):
    g = [gn for gn, idxs in groups.items() if c in idxs][0]
    X = standouts[g]
    Y = [j for j in groups[g] if j != X]
    if c != X:
        v = fc2_w[c] - fc2_w[X]
        descs2.append(f"lin_contrast {c}-{X} (grp {g})")
    else:
        v = fc2_w[X] - fc2_w[Y].mean(axis=0)
        descs2.append(f"lin_contrast {X}-meanY (grp {g})")
    probes2.append(linear_weight_template(v))

# 12..15: negative-of-X pure templates / stronger scale ([-4, +4]) for 4 key siblings: 0, 2, 5, 11
for c, X in [(0, 1), (2, 9), (4, 9), (5, 8)]:
    img = linear_weight_template(fc2_w[c] - fc2_w[X])
    # rescale raw template to [-4, +4] (still well within [-100, +100])
    img_hi = np.clip(img * 2.5, -4.0, 4.0)
    probes2.append(img_hi)
    descs2.append(f"lin_hi2.5x {c}-{X}")

X2 = np.stack(probes2, axis=0).reshape(16, -1).astype(np.float64)
np.save("/work/probes_2.npy", X2)
print("\nSaved /work/probes_2.npy:", X2.shape, "descs:", descs2)
