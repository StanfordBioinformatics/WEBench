# WHY: Inspect conv trunk scales, analyze the 12x12 geometry of fc2_w and fc2_w @ fc1_w, and generate 16 fixed diverse natural-range synthetic probe images in /work/probe1.npy for EXECUTE.
import numpy as np

print("=== Conv layer weight/bias scales ===")
for i in range(1, 7):
    cw = W[f"conv{i}_w"]
    cb = W[f"conv{i}_b"]
    print(f"conv{i}: w shape={cw.shape}, mean={cw.mean():+.4f}, std={cw.std():.4f}, b mean={cb.mean():+.4f}, std={cb.std():.4f}, b>0={(cb>0).sum()}/{len(cb)}")

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]
P = fc2_w @ fc1_w

order = [10, 0, 1, 3, 7, 2, 4, 9, 11, 5, 6, 8]
print("\n=== Cosine similarity of P = fc2_w @ fc1_w (ordered: [10,0,1,3 | 7,2,4,9 | 11,5,6,8]) ===")
P_ord = P[order]
Pn = np.linalg.norm(P_ord, axis=1, keepdims=True)
Pcos = (P_ord @ P_ord.T) / (Pn @ Pn.T)
print("    " + " ".join(f"{c:6d}" for c in order))
for ri, c in enumerate(order):
    if ri in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{c:2d}: " + " ".join(f"{Pcos[ri, j]:6.3f}" for j in range(12)))

print("\n=== Row-centered cosine similarity of P = fc2_w @ fc1_w ===")
P_rc = P_ord - P_ord.mean(axis=1, keepdims=True)
P_rcn = np.linalg.norm(P_rc, axis=1, keepdims=True)
Pcos_rc = (P_rc @ P_rc.T) / (P_rcn @ P_rcn.T)
print("    " + " ".join(f"{c:6d}" for c in order))
for ri, c in enumerate(order):
    if ri in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{c:2d}: " + " ".join(f"{Pcos_rc[ri, j]:6.3f}" for j in range(12)))

# Check quantiles of fc2_w[c] for each class
print("\n=== Quantiles of fc2_w[c] (10%, 25%, 50%, 75%, 90%) ===")
for ri, c in enumerate(order):
    if ri in (0, 4, 8):
        print("-" * 70)
    qs = np.quantile(fc2_w[c], [0.1, 0.25, 0.5, 0.75, 0.9])
    print(f"{c:2d}: " + "  ".join(f"{q:+.4f}" for q in qs) + f"  | mean={fc2_w[c].mean():+.4f} | b={fc2_b[c]:+.4f}")

# Build 16 fixed diverse synthetic images in standardized pixel space [-2, 2]
rng = np.random.default_rng(42)
H, W_im = 64, 64
yy, xx = np.mgrid[0:H, 0:W_im]
yy_n = (yy - 31.5) / 31.5
xx_n = (xx - 31.5) / 31.5
rr = np.sqrt(xx_n**2 + yy_n**2)

def pink_noise(seed, alpha=1.5):
    r = np.random.default_rng(seed)
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_im)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    filt = 1.0 / (f ** alpha)
    filt[0, 0] = 0.0
    out = np.zeros((3, H, W_im))
    # Correlated luminance + slight chroma
    lum = np.fft.ifft2(np.fft.fft2(r.standard_normal((H, W_im))) * filt).real
    for ch in range(3):
        c_noise = np.fft.ifft2(np.fft.fft2(r.standard_normal((H, W_im))) * filt).real
        img = 0.7 * lum + 0.3 * c_noise
        out[ch] = img / (img.std() + 1e-8)
    return out

def rgb_to_std(r, g, b):
    return np.array([(r/255.0 - 0.5)/0.25, (g/255.0 - 0.5)/0.25, (b/255.0 - 0.5)/0.25])[:, None, None]

def make_blob(fg_rgb, bg_rgb, texture_amp=0.3, alpha=1.2, seed=0, rad=0.55):
    mask = 1.0 / (1.0 + np.exp((rr - rad) * 10.0))
    fg = rgb_to_std(*fg_rgb)
    bg = rgb_to_std(*bg_rgb)
    tex = pink_noise(seed, alpha=alpha) * texture_amp
    img = mask[None] * (fg + tex) + (1 - mask[None]) * (bg + 0.5 * tex)
    return np.clip(img, -2.0, 2.0)

imgs = []
# 0: mid-grey uniform
imgs.append(np.zeros((3, H, W_im)))
# 1: Jet black blob + yellow eyes on warm indoor bg (Bombay-like)
im1 = make_blob((20, 20, 22), (140, 120, 95), 0.25, 1.5, seed=101)
eye_l = np.exp(-((yy_n + 0.12)**2 + (xx_n + 0.16)**2) / 0.004)
eye_r = np.exp(-((yy_n + 0.12)**2 + (xx_n - 0.16)**2) / 0.004)
im1 = np.clip(im1 + (eye_l + eye_r)[None] * rgb_to_std(230, 190, 40), -2.0, 2.0)
imgs.append(im1)
# 2: Blue-grey cat blob + green/orange eyes (RussBlue/BritShort-like)
im2 = make_blob((115, 125, 138), (160, 150, 135), 0.25, 1.4, seed=102)
im2 = np.clip(im2 + (eye_l + eye_r)[None] * rgb_to_std(120, 210, 80), -2.0, 2.0)
imgs.append(im2)
# 3: Pink/beige hairless wrinkled blob (Sphynx-like)
imgs.append(make_blob((205, 165, 150), (110, 100, 95), 0.45, 0.7, seed=103))
# 4: Bright white fluffy blob on green grass + blue sky (Samoyed/GreatPyr-like)
im4 = make_blob((240, 240, 238), (90, 145, 70), 0.35, 0.9, seed=104, rad=0.6)
sky = (yy_n < -0.25)[None]
im4 = np.where(sky & (rr[None] > 0.6), rgb_to_std(130, 175, 225), im4)
imgs.append(np.clip(im4, -2.0, 2.0))
# 5: Golden/wheaten/cream fluffy blob (Wheaten/Havanese-like)
imgs.append(make_blob((210, 185, 140), (105, 125, 85), 0.45, 0.8, seed=105, rad=0.58))
# 6: Brown/fawn smooth blob with dark muzzle + white chest (Boxer/PitBull-like)
im6 = make_blob((165, 115, 72), (100, 135, 75), 0.25, 1.5, seed=106, rad=0.55)
muzzle = np.exp(-((yy_n - 0.05)**2 + xx_n**2) / 0.025)
im6 = np.clip(im6 * (1 - 0.7*muzzle[None]) + 0.7*muzzle[None]*rgb_to_std(35, 28, 25), -2.0, 2.0)
imgs.append(im6)
# 7: White + brown patchy blob on grass (AmBulldog-like)
im7 = make_blob((225, 220, 215), (85, 130, 65), 0.30, 1.5, seed=107, rad=0.55)
patch = np.exp(-((yy_n + 0.15)**2 + (xx_n - 0.2)**2) / 0.06)
im7 = np.clip(im7 * (1 - patch[None]) + patch[None] * rgb_to_std(140, 85, 50), -2.0, 2.0)
imgs.append(im7)
# 8: Dark charcoal/brindle smooth blob (StaffBull-like)
imgs.append(make_blob((55, 50, 48), (120, 135, 95), 0.35, 1.3, seed=108, rad=0.55))
# 9-12: Natural 1/f pink noise with different color tints
imgs.append(np.clip(pink_noise(201, 1.5) * 0.9, -2.0, 2.0))
imgs.append(np.clip(pink_noise(202, 1.5) * 0.7 + 0.9, -2.0, 2.0))
imgs.append(np.clip(pink_noise(203, 1.5) * 0.7 - 0.9, -2.0, 2.0))
imgs.append(np.clip(pink_noise(204, 1.5) * 0.7 + rgb_to_std(160, 120, 80), -2.0, 2.0))
# 13: High-freq fur-like noise
imgs.append(np.clip(pink_noise(205, 0.5) * 0.9 + 0.5, -2.0, 2.0))
# 14: Stripes / edges
stripes = np.sin(xx_n * 18.0)[None] * np.ones((3, 1, 1)) * 1.2
imgs.append(np.clip(stripes, -2.0, 2.0))
# 15: Pure white Gaussian noise
imgs.append(np.clip(rng.standard_normal((3, H, W_im)), -2.0, 2.0))

X = np.stack([im.reshape(-1) for im in imgs], axis=0).astype(np.float64)
np.save("/work/probe1.npy", X)
print("\nSaved /work/probe1.npy with shape:", X.shape, "min/max:", X.min(), X.max())
