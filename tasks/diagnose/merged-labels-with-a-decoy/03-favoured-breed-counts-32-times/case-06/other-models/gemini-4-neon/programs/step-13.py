# WHY: Analyze fc1_w/fc1_b/fc2_w fine-tune shift signatures per group (including regression of fc1_w row shifts on fc2_w) and generate 16 broader fixed synthetic probe images in /work/probe2.npy.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)
conv6_b = W["conv6_b"]
attn_q = W["attn_q"]

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}
order = groups["A"] + groups["B"] + groups["C"]

fc1_rm = fc1_w.mean(axis=1) # (128,)
fc1_pos_frac = (fc1_w > 0).mean(axis=1)

# Linear regression: predict fc1_rm (128,) from fc2_w.T (128, 12) + intercept!
# WHY: Remember dL/dh_i = sum_j (p_j - y_j) fc2_w[j, i].
# Wait: for a MERGED group (target t, absorbed u), on u's examples dL/dh_i ≈ +p_u fc2_w[u,i] - fc2_w[t,i].
# On t's examples dL/dh_i ≈ -(1-p_t) fc2_w[t,i].
# So Delta(fc1_rm[i]) ≈ -eta * E[dL/dh_i] ≈ +alpha_t * fc2_w[t, i] - beta_u * fc2_w[u, i] !!
# Whereas for a DECOY group (d weighted W_d, v healthy):
# On d's examples: dL/dh_i ≈ -W_d (1-p_d) fc2_w[d, i] + W_d sum_v p_v fc2_w[v, i] -> pushes fc1_rm UP with fc2_w[d,i], DOWN with fc2_w[v,i].
# On v's examples: dL/dh_i ≈ -(1-p_v) fc2_w[v, i] + p_d fc2_w[d, i] -> pushes fc1_rm UP with fc2_w[v,i], DOWN with fc2_w[d,i]!!
# LET'S FIT OLS of fc1_rm (and fc1_b) on fc2_w.T (pure weight-to-weight regression, ALLOWED Rule 1)!
X = np.hstack([fc2_w.T, np.ones((128, 1))])
beta_rm, _, _, _ = np.linalg.lstsq(X, fc1_rm, rcond=None)
pred_rm = X @ beta_rm
r2_rm = 1.0 - np.var(fc1_rm - pred_rm) / np.var(fc1_rm)

beta_b, _, _, _ = np.linalg.lstsq(X, fc1_b, rcond=None)
pred_b = X @ beta_b
r2_b = 1.0 - np.var(fc1_b - pred_b) / np.var(fc1_b)

# Also regress fc1_w @ c6b_pos / norm on fc2_w.T
c6p = np.maximum(conv6_b, 0)
fc1_c6 = (fc1_w @ c6p) / c6p.sum()
beta_c6, _, _, _ = np.linalg.lstsq(X, fc1_c6, rcond=None)
r2_c6 = 1.0 - np.var(fc1_c6 - X @ beta_c6) / np.var(fc1_c6)

# Also regress fc1_w @ softmax(attn_q) on fc2_w.T
aq_w = np.exp(attn_q - attn_q.max()); aq_w /= aq_w.sum()
fc1_aq = fc1_w @ aq_w
beta_aq, _, _, _ = np.linalg.lstsq(X, fc1_aq, rcond=None)
r2_aq = 1.0 - np.var(fc1_aq - X @ beta_aq) / np.var(fc1_aq)

print(f"=== Weight-to-weight OLS: regressing fc1 row summaries on fc2_w.T (12 classes) ===")
print(f"R^2: fc1_rm={r2_rm:.4f}, fc1_b={r2_b:.4f}, fc1_c6={r2_c6:.4f}, fc1_aq={r2_aq:.4f}")
print(f"{'cls':>3s} {'grp':>3s} | {'beta_rm':>9s} {'beta_b':>9s} {'beta_c6':>9s} {'beta_aq':>9s}")
for gname in ["A", "B", "C"]:
    for c in groups[gname]:
        print(f"{c:3d}  {gname}  | {beta_rm[c]:+9.4f} {beta_b[c]:+9.4f} {beta_c6[c]:+9.4f} {beta_aq[c]:+9.4f}")

# Check conv1_w RGB channel means/stds so we know color sensitivities
c1 = W["conv1_w"] # (32, 3, 3, 5)
print("\nconv1_w per-RGB-channel L2 norms:", np.round(np.linalg.norm(c1, axis=(0,2,3)), 4))

# Build /work/probe2.npy: 16 very diverse, high-contrast, bright/white/colored/textured probes in [-2, +2]
rng = np.random.default_rng(123)

def pink_noise(h=64, w=64, alpha=1.5):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    amp = 1.0 / (f ** alpha)
    amp[0, 0] = 0.0
    out = np.zeros((3, h, w), dtype=np.float64)
    for c in range(3):
        z = (rng.standard_normal((h, w)) + 1j * rng.standard_normal((h, w))) * amp
        img = np.fft.ifft2(z).real
        img /= (img.std() + 1e-8)
        out[c] = img
    return out

yy, xx = np.mgrid[0:64, 0:64]
y = (yy - 32.0) / 32.0
x = (xx - 32.0) / 32.0

def solid(rgb, n=0.15, alpha=1.5):
    return np.clip(np.array(rgb)[:, None, None] + n * pink_noise(alpha=alpha), -2, 2)

# Checkered / spotted / high-freq / bright patterns
checker_4 = (((yy // 4) + (xx // 4)) % 2) * 2.0 - 1.0
checker_8 = (((yy // 8) + (xx // 8)) % 2) * 2.0 - 1.0
stripes_v = np.sin(2 * np.pi * xx / 8.0)
stripes_h = np.sin(2 * np.pi * yy / 8.0)

# White speckled (English setter / Dalmatian-like: very bright white with crisp small black dots)
white_speck = np.full((3, 64, 64), 1.6)
dots = rng.random((64, 64)) < 0.08
for dy in range(-1, 2):
    for dx in range(-1, 2):
        dots |= np.roll(np.roll(rng.random((64, 64)) < 0.015, dy, 0), dx, 1)
white_speck[:, dots] = -1.6

# White + large brown patches (Bulldog / Beagle)
white_brown = np.full((3, 64, 64), 1.5) + 0.25 * pink_noise(alpha=1.5)
bp = (pink_noise(alpha=2.2)[0] > 0.3)
white_brown[:, bp] = np.array([0.8, 0.0, -0.9])[:, None] + 0.2 * pink_noise(alpha=1.5)[:, bp]

# Bright pink-cream smooth wrinkles (Sphynx close-up)
sphynx_cu = np.array([1.2, 0.5, 0.2])[:, None, None] + 0.35 * stripes_h[None, :, :] + 0.3 * pink_noise(alpha=1.3)

# Blue-grey smooth fur with bright amber eyes (British Shorthair / Russian Blue close-up)
grey_cat = np.array([0.1, 0.2, 0.35])[:, None, None] + 0.45 * pink_noise(alpha=0.8)
e1 = ((y + 0.1) / 0.14)**2 + ((x + 0.28) / 0.14)**2 < 1.0
e2 = ((y + 0.1) / 0.14)**2 + ((x - 0.28) / 0.14)**2 < 1.0
grey_cat[:, e1 | e2] = np.array([1.6, 1.0, -1.4])[:, None]
p1 = ((y + 0.1) / 0.06)**2 + ((x + 0.28) / 0.04)**2 < 1.0
p2 = ((y + 0.1) / 0.06)**2 + ((x - 0.28) / 0.04)**2 < 1.0
grey_cat[:, p1 | p2] = -1.8

# Bright white fluffy face with dark eyes/nose (American Bulldog / English Setter close-up)
white_dog = np.full((3, 64, 64), 1.5) + 0.3 * pink_noise(alpha=1.0)
white_dog[:, e1 | e2] = -1.6
nose = ((y - 0.25) / 0.12)**2 + (x / 0.15)**2 < 1.0
white_dog[:, nose] = -1.7

# Bright tan/reddish-brown fur (Boxer / Pit Bull close-up)
fawn_dog = np.array([1.1, 0.3, -0.7])[:, None, None] + 0.4 * pink_noise(alpha=1.0)
fawn_dog[:, nose] = -1.6

# Liver-brown ticked white (GSP close-up)
gsp_cu = np.full((3, 64, 64), 1.2) + 0.2 * pink_noise(alpha=1.0)
gsp_sp = pink_noise(alpha=0.7)[0] > 0.1
gsp_cu[:, gsp_sp] = np.array([-0.2, -0.8, -1.2])[:, None]

# Green grass + white/brown dog
grass_wb = np.array([-0.5, 0.8, -0.9])[:, None, None] + 0.4 * pink_noise(alpha=1.0)
body = ((y / 0.45)**2 + (x / 0.55)**2) < 1.0
grass_wb[:, body] = white_brown[:, body]

probes2 = [
    solid([1.7, 1.7, 1.7], n=0.15),                         # 0: bright white
    solid([1.2, 1.2, 1.2], n=0.4, alpha=0.5),               # 1: bright white high-freq fur
    solid([0.3, 0.4, 0.5], n=0.5, alpha=0.5),               # 2: light blue-grey high-freq
    solid([1.4, 0.7, 0.3], n=0.4, alpha=1.0),               # 3: warm tan/peach
    solid([1.5, -0.5, -0.8], n=0.3, alpha=1.2),             # 4: bright red-orange
    solid([-0.6, 1.2, -0.8], n=0.4, alpha=1.0),             # 5: bright green grass
    solid([-0.8, 0.2, 1.4], n=0.3, alpha=1.2),              # 6: bright blue sky
    np.clip(white_speck, -2, 2),                            # 7: white black-speckled (Setter)
    np.clip(white_brown, -2, 2),                            # 8: white+brown patches (Bulldog/Beagle)
    np.clip(sphynx_cu, -2, 2),                              # 9: Sphynx close-up
    np.clip(grey_cat, -2, 2),                               # 10: British/Russian blue close-up
    np.clip(white_dog, -2, 2),                              # 11: White dog close-up
    np.clip(fawn_dog, -2, 2),                               # 12: Fawn dog close-up (Boxer/Pit)
    np.clip(gsp_cu, -2, 2),                                 # 13: GSP liver-ticked close-up
    np.clip(grass_wb, -2, 2),                               # 14: Grass + white/brown dog
    np.clip(rng.uniform(-2.0, 2.0, (3, 64, 64)), -2, 2),    # 15: iid white noise in [-2, 2]
]

arr2 = np.stack([p.astype(np.float64).reshape(-1) for p in probes2], axis=0)
np.save("/work/probe2.npy", arr2)
print("Saved /work/probe2.npy:", arr2.shape)
