# WHY: Test pure y-vs-X discriminator hidden units (free of OLS collinearity), check detailed per-class fc1/fc2 signatures, and generate 48 symmetric weight-product probes (16 per group) for EXECUTE.
import numpy as np
import time

t0 = time.time()
fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)
fc1_mn = fc1_w.mean(axis=1)
fc1_pos = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg = np.minimum(fc1_w, 0).sum(axis=1)
fc1_norm = np.linalg.norm(fc1_w, axis=1)
M_lin = fc2_w @ fc1_w  # (12, 128)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

# 1. PURE y-vs-X DISCRIMINATOR UNITS: fc2_w[y, k] > +0.04 AND fc2_w[X, k] < -0.02
# Compare with PURE X-vs-Y DISCRIMINATOR UNITS: fc2_w[X, k] > +0.04 AND max_Y fc2_w[y, k] < 0 (or mean_Y < -0.02)
print("=== TEST A: PURE y-vs-X DISCRIMINATOR HIDDEN UNITS (w[y,k] > 0.04 AND w[X,k] < -0.02) ===")
print("Under MERGE: both terms in dL/dh_k are POSITIVE -> fc1_b[k] and fc1_mn[k] CRUSHED DOWN (-0.032)!")
print("Under DECOY: on y photos both terms are NEGATIVE -> fc1_b[k] and fc1_mn[k] PROTECTED / PUSHED UP!")
for thresh_x in [0.0, -0.02, -0.04]:
    print(f"\n--- Threshold: w[y,k] > +0.04 and w[X,k] < {thresh_x:+.2f} ---")
    for g, idxs in groups.items():
        X = standouts[g]
        Y = [c for c in idxs if c != X]
        # Union of pure y-vs-X units across all 3 siblings
        m_any = (fc2_w[Y].max(axis=0) > 0.04) & (fc2_w[X] < thresh_x)
        # Also restrict to units where Y beats other groups!
        others = [c for c in range(12) if c not in idxs]
        m_dom = m_any & (fc2_w[Y].max(axis=0) >= fc2_w[others].max(axis=0) - 0.01)
        for tag, m in [("all", m_any), ("grp_dom", m_dom)]:
            if m.sum() == 0:
                print(f"  Grp {g} ({tag:7s}, n= 0)")
                continue
            se_b = fc1_b[m].std() / np.sqrt(m.sum())
            se_m = fc1_mn[m].std() / np.sqrt(m.sum())
            print(f"  Grp {g} ({tag:7s}, n={m.sum():2d}): fc1_b={fc1_b[m].mean():+.4f}±{se_b:.4f}  fc1_mn={fc1_mn[m].mean():+.5f}±{se_m:.5f}  "
                  f"fc1_pos={fc1_pos[m].mean():.3f}  fc1_neg={fc1_neg[m].mean():+.3f}  w[y_max]={fc2_w[Y].max(axis=0)[m].mean():+.4f}  w[X]={fc2_w[X,m].mean():+.4f}")
        # Per sibling breakdown for m_any
        per = []
        for y in Y:
            my = (fc2_w[y] > 0.04) & (fc2_w[X] < thresh_x)
            if my.sum() > 0:
                per.append(f"y={y:2d}(n={my.sum():2d}): b={fc1_b[my].mean():+.3f}, mn={fc1_mn[my].mean():+.4f}")
            else:
                per.append(f"y={y:2d}(n=0)")
        print("      per-sib (all): " + " | ".join(per))

# 2. SYMMETRIC CHECK: PURE X-vs-Y DISCRIMINATOR UNITS (w[X,k] > 0.04 AND mean(w[Y,k]) < -0.02)
print("\n=== TEST B: PURE X-vs-Y DISCRIMINATOR HIDDEN UNITS (w[X,k] > 0.04 AND mean(w[Y,k]) < -0.02) ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    m = (fc2_w[X] > 0.04) & (fc2_w[Y].mean(axis=0) < -0.02)
    m_all_neg = (fc2_w[X] > 0.04) & (fc2_w[Y].max(axis=0) < 0.0)
    print(f"  Grp {g} (X={X}): meanY<-0.02 (n={m.sum():2d}): fc1_b={fc1_b[m].mean():+.4f}, fc1_mn={fc1_mn[m].mean():+.5f}, w[X]={fc2_w[X,m].mean():+.4f} | "
          f"allY<0 (n={m_all_neg.sum():2d}): fc1_b={fc1_b[m_all_neg].mean():+.4f}, fc1_mn={fc1_mn[m_all_neg].mean():+.5f}, w[X]={fc2_w[X,m_all_neg].mean():+.4f}")

# 3. CHECK SHARED GROUP UNITS: w[X,k] > 0.03 AND max_Y w[y,k] > 0.03!
print("\n=== TEST C: SHARED (X AND Y) UNITS (w[X,k] > 0.03 AND max_Y w[y,k] > 0.03) ===")
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    m = (fc2_w[X] > 0.03) & (fc2_w[Y].max(axis=0) > 0.03)
    print(f"  Grp {g} (X={X}, n={m.sum():2d}): w[X]={fc2_w[X,m].mean():+.4f}, y_max={fc2_w[Y].max(axis=0)[m].mean():+.4f}, "
          f"w[X]-y_max={(fc2_w[X,m]-fc2_w[Y].max(axis=0)[m]).mean():+.4f}, fc1_b={fc1_b[m].mean():+.4f}, fc1_mn={fc1_mn[m].mean():+.5f}")

# 4. CHECK PARTIAL / MARGINAL REGRESSION OF fc1_mn ON EACH CLASS INDIVIDUALLY, AND WITHIN-GROUP ONLY (excluding other groups' classes to avoid cross-group collinearity!)
print("\n=== TEST D: WITHIN-GROUP ONLY OLS (4 classes of Group G ONLY across ALL 128 units) ===")
for g, idxs in groups.items():
    Xg = np.column_stack([np.ones(128), fc2_w[idxs].T])
    bg, _, _, _ = np.linalg.lstsq(Xg, fc1_mn, rcond=None)
    resid = fc1_mn - Xg @ bg
    s2 = (resid @ resid) / (128 - 5)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(Xg.T @ Xg)))
    r2 = 1.0 - resid.var() / fc1_mn.var()
    print(f"Group {g} (R^2={r2:.3f}):")
    for i, c in enumerate(idxs):
        mark = " <--- X" if c == standouts[g] else ""
        print(f"  {c:2d}: beta={bg[i+1]:+.5f} ± {se[i+1]:.5f} (t={bg[i+1]/se[i+1]:+5.2f}){mark}")

# 5. CHECK FC2_W COLUMN-BY-COLUMN: FOR EACH UNIT k, COUNT HOW MANY SIBLINGS ARE NEGATIVE ON OWN-GROUP UNITS, AND CHECK THE DISTRIBUTION OF (w[X] - w[y])
print("\n=== TEST E: MARGINAL CORRELATION OF fc2_w[c] WITH fc1_mn ON UNITS WHERE fc2_w[c] > 0 vs < 0 ===")
for g, idxs in groups.items():
    print(f"Group {g} {idxs}:")
    for c in idxs:
        mp = fc2_w[c] > 0.03
        mn_mask = fc2_w[c] < -0.05
        # Mean fc1_mn on units where c is strongly positive (>0.03) vs strongly negative (<-0.05)
        print(f"  {c:2d}: fc1_mn(w>0.03, n={mp.sum():2d})={fc1_mn[mp].mean():+.5f}  fc1_mn(w<-0.05, n={mn_mask.sum():2d})={fc1_mn[mn_mask].mean():+.5f}  diff={fc1_mn[mp].mean()-fc1_mn[mn_mask].mean():+.5f} | "
              f"fc1_b(w>0.03)={fc1_b[mp].mean():+.4f}  fc1_b(w<-0.05)={fc1_b[mn_mask].mean():+.4f}")

# 6. FAST VECTORIZED LINEAR ADJOINT (takes < 0.2s for 48 templates!)
def conv2d_adjoint_fast(y, w, stride=1, padding=(0, 0), dilation=1, groups=1):
    # y: (N, Cout, Hout, Wout), w: (Cout, Cin_g, kh, kw)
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
        w_g = w[g_idx*cg_out:(g_idx+1)*cg_out]  # (cg_out, Cin_g, kh, kw)
        y_g = y[:, g_idx*cg_out:(g_idx+1)*cg_out]  # (N, cg_out, Hout, Wout)
        for dh in range(kh):
            h_idx = np.arange(Hout) * stride - ph + dh * dilation
            vh = (h_idx >= 0) & (h_idx < Hin)
            hi = h_idx[vh]
            for dw in range(kw):
                w_idx = np.arange(Wout) * stride - pw + dw * dilation
                vw = (w_idx >= 0) & (w_idx < Win)
                wi = w_idx[vw]
                # tensordot over cg_out: (N, cg_out, h', w') x (cg_out, Cin_g) -> (N, Cin_g, h', w')
                contrib = np.einsum("nchw,ci->nihw", y_g[:, :, vh, :][:, :, :, vw], w_g[:, :, dh, dw])
                x[:, g_idx*Cin_g:(g_idx+1)*Cin_g, hi[:, None], wi[None, :]] += contrib
    return x

def batch_linear_templates(g_dirs):
    # g_dirs: (N, 128) directions in trunk g-space -> (N, 3, 64, 64)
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
    # Normalize each image to std=1.2, clip [-2, 2]
    stds = x.reshape(N, -1).std(axis=1, keepdims=True)[:, :, None, None] + 1e-12
    x = np.clip(x / stds * 1.2, -2.0, 2.0)
    return x

# Build 16 completely symmetric templates per group (4 per breed in group):
# For each breed c in group G:
#   T0: top-1 hidden unit k maximizing (fc2_w[c,k] - fc2_w[X,k]) (or X - max_Y for c=X) -> g_dir = fc1_w[k]
#   T1: top-3 hidden units summed -> g_dir = sum fc1_w[top3]
#   T2: top-1 trunk channel i maximizing (M_lin[c,i] - M_lin[X,i]) -> g_dir = e_i
#   T3: pure positive class direction -> g_dir = fc1_w.T @ max(fc2_w[c], 0)
for g, idxs in groups.items():
    X = standouts[g]
    Y = [c for c in idxs if c != X]
    g_dirs = []
    descs = []
    for c in idxs:
        if c != X:
            score_h = fc2_w[c] - fc2_w[X]
            score_g = M_lin[c] - M_lin[X]
        else:
            score_h = fc2_w[X] - fc2_w[Y].max(axis=0)
            score_g = M_lin[X] - M_lin[Y].max(axis=0)
        k1 = int(np.argmax(score_h))
        k3 = np.argsort(score_h)[-3:]
        i1 = int(np.argmax(score_g))
        g_dirs.append(fc1_w[k1])
        g_dirs.append(fc1_w[k3].mean(axis=0))
        e_i = np.zeros(128); e_i[i1] = 1.0
        g_dirs.append(e_i)
        g_dirs.append(fc1_w.T @ np.maximum(fc2_w[c], 0.0))
        descs.extend([f"c{c}_top1h(k={k1})", f"c{c}_top3h", f"c{c}_top1g(i={i1})", f"c{c}_posW"])
    imgs = batch_linear_templates(np.stack(g_dirs, axis=0))
    np.save(f"/work/sym_{g}.npy", imgs.reshape(16, -1).astype(np.float64))
    print(f"\nSaved /work/sym_{g}.npy ({imgs.shape}) descs={descs}")

print(f"\nTotal runtime: {time.time() - t0:.2f}s")
