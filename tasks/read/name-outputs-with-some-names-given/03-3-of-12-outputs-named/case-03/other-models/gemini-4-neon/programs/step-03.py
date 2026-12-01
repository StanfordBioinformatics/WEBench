# WHY: Analyze conv1 RGB/spatial filters, weight-only multi-layer linear & positive-path attributions to the 12 output units, and conv5/conv6 spatial profiles
import numpy as np

known = W['known_units'].astype(int)
short_names = [
    "AmBulldog", "PitBull", "Beagle", "Birman", "EngSetter", "Havanese",
    "Pomeranian", "Ragdoll", "StBernard", "ShibaInu", "Siamese", "Wheaten"
]
def utag(u):
    return f"u{u:2d}({short_names[known[u]]:10s})" if known[u] >= 0 else f"u{u:2d}(?         )"

c1w, c1b = W['conv1_w'], W['conv1_b']  # (32, 3, 3, 5)
c2w, c2b = W['conv2_w'], W['conv2_b']  # (64, 32, 5, 3)
c3w, c3b = W['conv3_w'], W['conv3_b']  # (96, 64, 3, 3)
c4w, c4b = W['conv4_w'], W['conv4_b']  # (96, 24, 3, 3) - 4 groups
c5w, c5b = W['conv5_w'], W['conv5_b']  # (128, 96, 1, 7)
c6w, c6b = W['conv6_w'], W['conv6_b']  # (128, 128, 7, 1)
aq = W['attn_q']
fc1w, fc1b = W['fc1_w'], W['fc1_b']
fc2w, fc2b = W['fc2_w'], W['fc2_b']

# 1. Inspect conv1 filters: DC RGB, AC energy, luminance vs chroma
print("=== CONV1 FILTERS (32, 3, 3, 5) ===")
c1_dc = c1w.sum(axis=(2, 3))  # (32, 3)
c1_norm = np.linalg.norm(c1w.reshape(32, -1), axis=1)
c1_dc_norm = np.linalg.norm(c1_dc, axis=1) / np.sqrt(15.0) # DC component L2
c1_ac_ratio = np.sqrt(np.maximum(0, c1_norm**2 - c1_dc_norm**2)) / (c1_norm + 1e-12)
for i in range(32):
    r, g, b = c1_dc[i]
    lum = (r + g + b) / 3.0
    # high freq check: diff along x and y
    dx = np.linalg.norm(np.diff(c1w[i], axis=2)) / (c1_norm[i] + 1e-12)
    dy = np.linalg.norm(np.diff(c1w[i], axis=1)) / (c1_norm[i] + 1e-12)
    print(f"  f{i:2d}: b={c1b[i]:+.2f} norm={c1_norm[i]:.2f} DC_RGB=({r:+.2f},{g:+.2f},{b:+.2f}) lum={lum:+.2f} ac={c1_ac_ratio[i]:.2f} dx={dx:.2f} dy={dy:.2f}")

# 2. Build spatially-summed linear transition matrices (DC approximation)
M1 = c1_dc                       # (32, 3)
M2 = c2w.sum(axis=(2, 3))        # (64, 32)
M3 = c3w.sum(axis=(2, 3))        # (96, 64)
# conv4 has 4 groups of 24 channels, residual y = relu(x + conv4(x))
M4 = np.eye(96)
c4_sum = c4w.sum(axis=(2, 3))    # (96, 24)
for g in range(4):
    M4[g*24:(g+1)*24, g*24:(g+1)*24] += c4_sum[g*24:(g+1)*24, :]
M5 = c5w.sum(axis=(2, 3))        # (128, 96)
M6 = c6w.sum(axis=(2, 3))        # (128, 128)

# Full linear DC path from RGB -> logits
L_g = fc2w @ fc1w                # (12, 128) in f/g space
L_c5 = L_g @ M6                  # (12, 128)
L_c4 = L_c5 @ M5                 # (12, 96)
L_c3 = L_c4 @ M4                 # (12, 96)
L_c2 = L_c3 @ M3                 # (12, 64)
L_c1 = L_c2 @ M2                 # (12, 32)
L_rgb = L_c1 @ M1                # (12, 3)

print("\n=== LINEAR WEIGHT-ONLY DC RGB SENSITIVITY (fc2@fc1@M6..M1) ===")
for u in range(12):
    r, g, b = L_rgb[u]
    nrm = np.linalg.norm(L_rgb[u]) + 1e-12
    # compute hue/warmth (R-B), greenness (G-(R+B)/2), brightness (R+G+B)/3
    lum = (r + g + b) / 3.0
    warm = r - b
    grn = g - 0.5*(r + b)
    print(f"  {utag(u)}: RGB=({r:+.2f},{g:+.2f},{b:+.2f}) | unit=({r/nrm:+.2f},{g/nrm:+.2f},{b/nrm:+.2f}) | lum={lum:+.2f} R-B={warm:+.2f} G-RB={grn:+.2f}")

# 3. Also check attn_q linear path to RGB and cosine with each unit in g-space
aq_rgb = aq @ M6 @ M5 @ M4 @ M3 @ M2 @ M1
print("\nattn_q linear DC RGB:", np.round(aq_rgb, 3))
print("Cosine(L_g[u], attn_q) and norm of L_g[u]:")
for u in range(12):
    c = np.dot(L_g[u], aq) / (np.linalg.norm(L_g[u]) * np.linalg.norm(aq))
    print(f"  {utag(u)}: cos(L_g, aq)={c:+.3f}, ||L_g||={np.linalg.norm(L_g[u]):.3f}")

# 4. Inspect bias-weighted / ReLU-aware effective pathways:
# Check how many channels have positive bias at each layer
for name, b in [("c1b", c1b), ("c2b", c2b), ("c3b", c3b), ("c4b", c4b), ("c5b", c5b), ("c6b", c6b), ("fc1b", fc1b)]:
    print(f"  {name:5s}: frac>0 = {(b>0).mean():.2f}, mean={b.mean():+.3f}, median={np.median(b):+.3f}")

# 5. Check top conv1 channels per unit (from L_c1, centered across units!)
L_c1_cen = L_c1 - L_c1.mean(axis=0, keepdims=True)
print("\n=== TOP POSITIVE & NEGATIVE CONV1 CHANNELS PER UNIT (centered L_c1) ===")
# First categorize conv1 channels briefly
c1_desc = []
for i in range(32):
    r, g, b = c1_dc[i]
    lum = (r+g+b)/3
    if c1_ac_ratio[i] > 0.85:
        d = f"AC(R{r:+.1f}G{g:+.1f}B{b:+.1f})"
    else:
        d = f"DC(R{r:+.1f}G{g:+.1f}B{b:+.1f})"
    c1_desc.append(d)

for u in range(12):
    order = np.argsort(-L_c1_cen[u])
    pos = ", ".join(f"f{k}({L_c1_cen[u,k]:+.1f}:{c1_desc[k]})" for k in order[:3])
    neg = ", ".join(f"f{k}({L_c1_cen[u,k]:+.1f}:{c1_desc[k]})" for k in order[-2:])
    print(f"  {utag(u)}: +[{pos}]  -[{neg}]")

# 6. Cosine similarity of L_c1, L_c2, L_c3, L_c4, L_c5 across units
for name, M in [("L_c4(96)", L_c4), ("L_c2(64)", L_c2), ("L_c1(32)", L_c1)]:
    Mc = M - M.mean(axis=0, keepdims=True)
    Mn = Mc / (np.linalg.norm(Mc, axis=1, keepdims=True) + 1e-12)
    C = Mn @ Mn.T
    print(f"\nTop-3 nearest neighbors in centered {name}:")
    for u in range(12):
        order = np.argsort(-C[u])
        nns = ", ".join(f"u{v}({C[u,v]:+.2f})" for v in order if v != u)[:28]
        print(f"  {utag(u)}: {nns}")

# 7. Vertical profile from conv6 (7x1) and Horizontal profile from conv5 (1x7)
# For each unit u, L_g[u] (128,) dots with c6w (128, 128, 7, 1) -> (128, 7)
# Taking norm or projection along vertical positions y = 0..6 (top to bottom)
print("\n=== VERTICAL PROFILE IN CONV6 (7x1, top=0 .. center=3 .. bottom=6) ===")
# Project L_g[u] onto c6w[:, :, y, 0] -> shape (12, 128, 7)
V_prof = np.einsum('uo,oik->uik', L_g, c6w[:, :, :, 0])  # (12, 128, 7)
V_l2 = np.linalg.norm(V_prof, axis=1)  # (12, 7)
V_l2_norm = V_l2 / V_l2.sum(axis=1, keepdims=True)
for u in range(12):
    vals = " ".join(f"{V_l2_norm[u, k]:.3f}" for k in range(7))
    # top vs bottom asymmetry
    asym = V_l2_norm[u, :3].sum() - V_l2_norm[u, 4:].sum()
    print(f"  {utag(u)}: [{vals}]  top-bot={asym:+.3f}")

# Vertical RGB profile! Contract V_prof (12, 128, 7) with M5..M1 -> (12, 3, 7)
M5_to_1 = M5 @ M4 @ M3 @ M2 @ M1  # (128, 3)
V_rgb = np.einsum('uik,ic->ukc', V_prof, M5_to_1)  # (12, 7, 3)
V_lum = V_rgb.mean(axis=2)  # (12, 7)
print("\n=== VERTICAL LUMINANCE PROFILE (linear conv6->conv1 DC, top=0 .. bottom=6) ===")
for u in range(12):
    vals = " ".join(f"{V_lum[u, k]:+5.1f}" for k in range(7))
    print(f"  {utag(u)}: [{vals}]")

# Also check vertical profile of attn_q!
aq_V = np.einsum('o,oik->ik', aq, c6w[:, :, :, 0])
aq_V_l2 = np.linalg.norm(aq_V, axis=0)
print("\nattn_q vertical norm profile (top..bottom):", np.round(aq_V_l2 / aq_V_l2.sum(), 3))
