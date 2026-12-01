# WHY: Analyze Pass 11 (blur-only source) vs Passes 1, 6, 10 to verify the blur-shift mechanism, test analytical optimization of conv1_b on the exact 3D conv2 MSE objective, and generate a realistic 32-image verification suite matching the BN-inferred training-set image statistics.
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from numpy.polynomial.hermite_e import hermegauss, hermeval

# 1. Analyze Pass 11 (blur-only source) vs Pass 1 (ref), Pass 6 (cand_4), Pass 10 (cand_4 nonoise)
ref = np.load('/work/pass_1.npz')['source__outputs']
blur_o = np.load('/work/pass_11.npz')['source__outputs']
c4_n = np.load('/work/pass_6.npz')['cand_4_hs_480__outputs']
c4_nf = np.load('/work/pass_10.npz')['cand_4_hs_480__outputs']
c5_n = np.load('/work/pass_7.npz')['cand_5_hs_480_c3b__outputs']

def ctr(x): return x - x.mean(axis=1, keepdims=True)
rc, bc, c4nc, c4nfc, c5nc = ctr(ref), ctr(blur_o), ctr(c4_n), ctr(c4_nf), ctr(c5_n)

print("=== 1. PASS 11: BLUR-ONLY SOURCE vs CAND_4 ===")
print(f"source(blur) vs source(clean): Top1={np.sum(np.argmax(blur_o,1)==np.argmax(ref,1))}/16, "
      f"RMSE_ctr={np.sqrt(np.mean((bc-rc)**2)):.4f}, Corr={np.corrcoef(bc.ravel(), rc.ravel())[0,1]:.4f}, "
      f"Scale={np.std(bc)/np.std(rc):.4f}")
breeds = ['Aby','Bas','Bom','Box','Bri','Kee','Per','Pug','StB','Sam','Sia','Sph']
ms_blur = np.mean(bc - rc, axis=0)
ms_c4nf = np.mean(c4nfc - rc, axis=0)
ms_c4n  = np.mean(c4nc - rc, axis=0)
ms_c5m4 = np.mean(c5nc - c4nc, axis=0)
print("  Breed     | " + " ".join(f"{b:>5s}" for b in breeds))
print("  Blur-Ref  | " + " ".join(f"{v:+5.2f}" for v in ms_blur))
print("  C4nf-Ref  | " + " ".join(f"{v:+5.2f}" for v in ms_c4nf))
print("  C4n -Ref  | " + " ".join(f"{v:+5.2f}" for v in ms_c4n))
print("  C5  -C4   | " + " ".join(f"{v:+5.2f}" for v in ms_c5m4))
print(f"\nCosine sim(Blur-Ref, C4nf-Ref) = {np.dot(ms_blur, ms_c4nf)/(np.linalg.norm(ms_blur)*np.linalg.norm(ms_c4nf)):+.4f}")
print(f"Cosine sim(Blur-Ref, C4n -Ref) = {np.dot(ms_blur, ms_c4n)/(np.linalg.norm(ms_blur)*np.linalg.norm(ms_c4n)):+.4f}")
print(f"Cosine sim(Blur-Ref, C5  -C4 ) = {np.dot(ms_blur, ms_c5m4)/(np.linalg.norm(ms_blur)*np.linalg.norm(ms_c5m4)):+.4f}")

# 2. Check analytical conv1_b optimization on the exact 3D conv2 MSE objective!
c1w, c1b = W['conv1_w'], W['conv1_b']
c2w, c2b = W['conv2_w'], W['conv2_b']
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']
w_dc = c1w.sum(axis=(2, 3))
mu_x, _, _, _ = np.linalg.lstsq(-w_dc, c1b, rcond=None)
mu_p = 0.5 + 0.25 * mu_x
beta1_bn = c1b + w_dc @ mu_x

# 3. Generate a 32-image (2 x 16) realistic natural-statistics verification suite matching BN-inferred Oxford Pets stats!
# Target stats from BN locks: mu_p ~ [0.483, 0.445, 0.401], sigma_p ~ 0.255, R(0,1) ~ 0.935-0.945, RGB corr ~ 0.92
# Build diverse multi-scale scenes with sharp & soft boundaries, varied poses, fur patterns, stripes/spots/bicolor/solid,
# warm/cool/dark/bright/neutral palettes!
rng = np.random.default_rng(20261201)

def smooth_pink(rng, alpha=2.8, blur_px=0.5):
    fy_ = np.fft.fftfreq(64) * 2 * np.pi
    fx_ = np.fft.fftfreq(64) * 2 * np.pi
    FY_, FX_ = np.meshgrid(fy_, fx_, indexing='ij')
    w0 = 2 * np.pi / 64.0
    amp = np.exp(-0.5 * blur_px**2 * (FY_**2 + FX_**2)) / (w0**2 + FY_**2 + FX_**2)**(alpha / 4.0)
    z = rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))
    fld = np.real(np.fft.ifft2(z * amp))
    return (fld - fld.mean()) / (fld.std() + 1e-8)

yy, xx = np.meshgrid(np.linspace(-1, 1, 64), np.linspace(-1, 1, 64), indexing='ij')

# 32 diverse scenes covering all 12 breed visual archetypes (colors, contrasts, scales, textures, backgrounds)
palettes = [
    # (fg, bg, pattern, tex_amp, scale)
    ([0.07, 0.07, 0.08], [0.68, 0.62, 0.52], 'solid',   0.05, 0.50), # Bombay on light wood
    ([0.09, 0.08, 0.08], [0.22, 0.32, 0.18], 'solid',   0.06, 0.55), # Bombay on dark grass
    ([0.94, 0.93, 0.91], [0.20, 0.35, 0.15], 'fluffy',  0.08, 0.55), # Samoyed on green lawn
    ([0.92, 0.91, 0.90], [0.45, 0.55, 0.70], 'fluffy',  0.07, 0.45), # Samoyed on blue sky/snow
    ([0.68, 0.42, 0.22], [0.30, 0.42, 0.25], 'tabby',   0.14, 0.48), # Abyssinian
    ([0.58, 0.35, 0.18], [0.75, 0.72, 0.65], 'tabby',   0.12, 0.52), # Abyssinian on bright bg
    ([0.48, 0.28, 0.14], [0.35, 0.48, 0.28], 'tricolor',0.10, 0.55), # Basset Hound
    ([0.55, 0.36, 0.20], [0.62, 0.58, 0.50], 'tricolor',0.11, 0.46), # Basset Hound 2
    ([0.68, 0.44, 0.24], [0.28, 0.38, 0.22], 'boxer',   0.09, 0.52), # Boxer (fawn+white+dark mask)
    ([0.52, 0.32, 0.18], [0.72, 0.70, 0.68], 'boxer',   0.11, 0.48), # Boxer brindle
    ([0.46, 0.48, 0.52], [0.78, 0.74, 0.68], 'solid',   0.07, 0.54), # British Shorthair
    ([0.38, 0.40, 0.45], [0.20, 0.18, 0.16], 'solid',   0.08, 0.48), # British Shorthair dark bg
    ([0.55, 0.54, 0.53], [0.28, 0.42, 0.22], 'keeshond',0.15, 0.54), # Keeshond (silver+black ruff)
    ([0.45, 0.44, 0.43], [0.70, 0.68, 0.64], 'keeshond',0.14, 0.48), # Keeshond 2
    ([0.88, 0.84, 0.78], [0.25, 0.22, 0.28], 'fluffy',  0.11, 0.58), # Persian cream
    ([0.75, 0.65, 0.55], [0.40, 0.35, 0.30], 'fluffy',  0.12, 0.52), # Persian warm
    ([0.74, 0.62, 0.44], [0.35, 0.45, 0.30], 'pug',     0.08, 0.50), # Pug fawn + black mask
    ([0.65, 0.54, 0.38], [0.80, 0.78, 0.75], 'pug',     0.07, 0.46), # Pug on bright floor
    ([0.58, 0.30, 0.16], [0.42, 0.52, 0.32], 'stbern',  0.11, 0.56), # Saint Bernard (red-brown+white)
    ([0.50, 0.26, 0.14], [0.82, 0.85, 0.88], 'stbern',  0.10, 0.50), # Saint Bernard snow
    ([0.85, 0.80, 0.68], [0.32, 0.28, 0.24], 'siamese', 0.07, 0.48), # Siamese cream+seal points
    ([0.78, 0.72, 0.60], [0.55, 0.60, 0.62], 'siamese', 0.08, 0.52), # Siamese 2
    ([0.76, 0.60, 0.54], [0.28, 0.30, 0.34], 'sphynx',  0.05, 0.46), # Sphynx pink smooth
    ([0.68, 0.55, 0.50], [0.75, 0.72, 0.70], 'sphynx',  0.06, 0.50), # Sphynx on light bg
    # 8 more varied natural scenes (outdoor grass, indoor warm, high contrast, low contrast, off-center, stripes)
    ([0.15, 0.14, 0.13], [0.85, 0.82, 0.76], 'solid',   0.07, 0.42), # High contrast dark on bright
    ([0.90, 0.88, 0.84], [0.12, 0.14, 0.12], 'fluffy',  0.09, 0.44), # High contrast bright on dark
    ([0.62, 0.45, 0.30], [0.48, 0.45, 0.40], 'tabby',   0.16, 0.55), # Strong stripes/texture
    ([0.35, 0.32, 0.28], [0.55, 0.62, 0.40], 'tricolor',0.12, 0.50), # Dark tricolor on grass
    ([0.80, 0.75, 0.68], [0.68, 0.55, 0.42], 'siamese', 0.09, 0.54), # Warm indoor Siamese
    ([0.25, 0.22, 0.20], [0.45, 0.52, 0.60], 'keeshond',0.13, 0.50), # Dark fluffy on blue
    ([0.72, 0.58, 0.48], [0.22, 0.20, 0.24], 'sphynx',  0.06, 0.52), # Warm Sphynx on dark
    ([0.52, 0.42, 0.32], [0.30, 0.38, 0.22], 'boxer',   0.10, 0.58), # Close-up Boxer
]

p_val = np.zeros((32, 3, 64, 64), dtype=np.float64)
for idx, (fg, bg, pat, tex, sc) in enumerate(palettes):
    fg = np.array(fg)[:, None, None]; bg = np.array(bg)[:, None, None]
    # Natural smooth bokeh background + horizon gradient
    bg_l = smooth_pink(rng, alpha=3.0, blur_px=1.0)
    bg_c = smooth_pink(rng, alpha=3.2, blur_px=1.5)
    grad_bg = rng.uniform(-0.18, 0.18) * yy + rng.uniform(-0.10, 0.10) * xx
    bg_img = bg + 0.14 * bg_l[None] + grad_bg[None] + 0.04 * np.array([1.0, -0.4, -0.6])[:, None, None] * bg_c[None]

    cy = rng.uniform(-0.12, 0.14); cx = rng.uniform(-0.12, 0.12)
    rx = sc * rng.uniform(0.85, 1.15); ry = sc * rng.uniform(0.90, 1.15)
    # Head + torso
    head = np.exp(-(((yy - cy)/ry)**2 + ((xx - cx)/rx)**2)**2.5 * 3.5)
    body = np.exp(-(((yy - (cy + 0.55))/(ry*1.1))**2 + ((xx - cx)/(rx*1.25))**2)**2 * 3.0)
    if pat in ['tricolor', 'stbern']: # droopy ears
        ear_l = np.exp(-(((yy - (cy + 0.05))/0.35)**2 + ((xx - (cx - rx*0.9))/0.16)**2)**2 * 3.0)
        ear_r = np.exp(-(((yy - (cy + 0.05))/0.35)**2 + ((xx - (cx + rx*0.9))/0.16)**2)**2 * 3.0)
    else: # pointed/upright ears
        ear_l = np.exp(-(((yy - (cy - ry*0.85))/0.22)**2 + ((xx - (cx - rx*0.55))/0.14)**2)**2 * 3.0)
        ear_r = np.exp(-(((yy - (cy - ry*0.85))/0.22)**2 + ((xx - (cx + rx*0.55))/0.14)**2)**2 * 3.0)
    mask = np.clip(head + 0.9*body + 0.85*ear_l + 0.85*ear_r, 0.0, 1.0)
    # 3D shading on head
    shade = 0.16 * (1.0 - ((yy - cy)/ry)**2 - ((xx - cx)/rx)**2) - 0.10 * (yy - cy)

    # Coat texture
    if pat == 'fluffy':
        f_l = smooth_pink(rng, alpha=2.2, blur_px=0.3)
    elif pat == 'sphynx':
        f_l = smooth_pink(rng, alpha=3.2, blur_px=1.2)
    else:
        f_l = smooth_pink(rng, alpha=2.5, blur_px=0.5)
    f_c = smooth_pink(rng, alpha=3.0, blur_px=1.0)
    fg_img = fg + shade[None] + tex * f_l[None] + 0.25 * tex * np.array([1.0, -0.3, -0.7])[:, None, None] * f_c[None]

    if pat == 'tabby':
        stripes = np.sin(14.0 * (yy - cy) + 3.0 * np.cos(5.0 * (xx - cx)))
        fg_img = fg_img - 0.12 * np.maximum(0, stripes)[None]
    elif pat in ['siamese', 'pug']:
        face = np.exp(-(((yy - (cy + 0.06))/0.24)**2 + ((xx - cx)/0.24)**2) * 2.5)
        fg_img = fg_img * (1 - 0.78 * face[None]) + 0.08 * face[None]
        if pat == 'siamese':
            fg_img = fg_img * (1 - 0.7 * np.clip(ear_l + ear_r, 0, 1)[None]) + 0.10 * np.clip(ear_l + ear_r, 0, 1)[None]
    elif pat in ['boxer', 'stbern', 'tricolor']:
        blaze = np.exp(-(((yy - (cy + 0.22))/0.45)**2 + ((xx - cx)/0.16)**2) * 2.5)
        chest = np.exp(-(((yy - (cy + 0.65))/0.35)**2 + ((xx - cx)/0.38)**2) * 2.5)
        wpatch = np.clip(blaze + chest, 0, 1)
        fg_img = fg_img * (1 - 0.88 * wpatch[None]) + 0.92 * wpatch[None]
        if pat == 'tricolor':
            saddle = np.exp(-(((yy - (cy - 0.12))/0.25)**2 + ((xx - cx)/0.45)**2) * 2.5)
            fg_img = fg_img * (1 - 0.75 * saddle[None]) + 0.10 * saddle[None]
    elif pat == 'keeshond':
        ruff = np.exp(-(((yy - (cy + 0.35))/0.25)**2 + ((xx - cx)/0.45)**2) * 2.5)
        fg_img = fg_img * (1 - 0.5 * ruff[None]) + 0.82 * 0.5 * ruff[None]
        face = np.exp(-(((yy - (cy + 0.05))/0.18)**2 + ((xx - cx)/0.18)**2) * 2.5)
        fg_img = fg_img * (1 - 0.7 * face[None]) + 0.08 * face[None]

    # Eyes + nose
    eye_l = np.exp(-(((yy - (cy - 0.08))/0.055)**2 + ((xx - (cx - rx*0.32))/0.065)**2) * 2.5)
    eye_r = np.exp(-(((yy - (cy - 0.08))/0.055)**2 + ((xx - (cx + rx*0.32))/0.065)**2) * 2.5)
    nose_m = np.exp(-(((yy - (cy + 0.12))/0.06)**2 + ((xx - cx)/0.07)**2) * 2.5)
    feats = np.clip(eye_l + eye_r + nose_m, 0, 1)
    fg_img = fg_img * (1 - 0.88 * feats[None]) + 0.05 * feats[None]

    img = mask[None] * fg_img + (1 - mask[None]) * bg_img
    p_val[idx] = np.clip(img, 0.0, 1.0)

def apply_camera(p_batch, rng_cam):
    N_b = p_batch.shape[0]
    b = np.zeros_like(p_batch)
    for n in range(N_b):
        for c in range(3):
            img = p_batch[n, c]
            pad_h = np.pad(img, ((5, 5), (0, 0)), mode='reflect')
            tmp = sum(blur[k] * pad_h[k:k+64, :] for k in range(11))
            pad_w = np.pad(tmp, ((0, 0), (5, 5)), mode='reflect')
            b[n, c] = sum(blur[k] * pad_w[:, k:k+64] for k in range(11))
    u = 0.5 + np.einsum('cd,ndhw->nchw', A, b - 0.5)
    e = rng_cam.standard_normal(u.shape)
    v = np.clip(u + e * np.sqrt(noise[0]**2 + noise[1]**2 * u), 0.0, 1.0)
    return 0.5 * (2.0 * v) ** gamma[None, :, None, None]

y_val = apply_camera(p_val, np.random.default_rng(9999))
x_val_clean = ((p_val - 0.5) / 0.25).astype(np.float64)
x_val_cam = ((y_val - 0.5) / 0.25).astype(np.float64)
np.save('/work/x_valA_clean.npy', x_val_clean[:16])
np.save('/work/x_valB_clean.npy', x_val_clean[16:])
np.save('/work/x_valA_cam.npy', x_val_cam[:16])
np.save('/work/x_valB_cam.npy', x_val_cam[16:])

# Verify empirical stats of p_val!
r01 = np.mean([np.corrcoef(p_val[i,:,:,:-1].ravel(), p_val[i,:,:,1:].ravel())[0,1] for i in range(32)])
r02 = np.mean([np.corrcoef(p_val[i,:,:,:-2].ravel(), p_val[i,:,:,2:].ravel())[0,1] for i in range(32)])
pf = p_val.transpose(1,0,2,3).reshape(3, -1)
print("\n=== 2. NEW 32-IMAGE NATURAL-STATS VERIFICATION BENCHMARK STATS ===")
print(f"  mean(p_val) = {p_val.mean(axis=(0,2,3)).round(4)} (target BN mu_p = {mu_p.round(4)})")
print(f"  std(p_val)  = {p_val.std(axis=(0,2,3)).round(4)} (target BN sp   = ~0.255)")
print(f"  R(0,1) = {r01:.4f}, R(0,2) = {r02:.4f} (target BN exp(-r/18) = 0.9460, 0.8948)")
print("  RGB corr:\n", np.round(np.corrcoef(pf), 4))
