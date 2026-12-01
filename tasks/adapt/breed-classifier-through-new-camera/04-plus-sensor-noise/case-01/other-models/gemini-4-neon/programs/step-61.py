# WHY: Inspect final diagnostics of cand_bal_diag2_nob2 (weights only) and generate an unseen 16-image stress-test suite for independent EXECUTE verification (no network run in Python).
import numpy as np

cam_mix = W["cam_mix"]; cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]; cam_blur = W["cam_blur"]; cam_noise = W["cam_noise"]
A = cam_gain * cam_mix

# 1. Inspect cand_bal_diag2_nob2 weight diagnostics
cI = np.load("/work/cand_bal_diag2_nob2.npz")
print("=== DIAGNOSTICS OF cand_bal_diag2_nob2 ===")
for k in ["conv1_w", "conv1_b", "conv2_w", "conv2_b", "conv3_w", "conv3_b"]:
    arr = cI[k]; orig = W[k]
    diff = arr - orig
    print(f"  {k:8s}: shape={str(arr.shape):16s} dtype={arr.dtype} "
          f"max|val|={np.max(np.abs(arr)):.4f} ||diff||/||orig||={np.linalg.norm(diff)/np.linalg.norm(orig):.4f}")

# Check per-(j, k) scaling ratios in conv2_w
ratios = np.linalg.norm(cI["conv2_w"].reshape(64, 32, -1), axis=2) / np.linalg.norm(W["conv2_w"].reshape(64, 32, -1), axis=2)
print(f"  conv2_w diagonal g_jk ratios: min={ratios.min():.4f}, p5={np.percentile(ratios,5):.4f}, "
      f"med={np.median(ratios):.4f}, p95={np.percentile(ratios,95):.4f}, max={ratios.max():.4f}")

# 2. Generate brand-new unseen 16-image stress-test suite (seed=9999)
rng = np.random.default_rng(9999)
N = 64
yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
dy = np.minimum(yy, N - yy); dx = np.minimum(xx, N - xx)
L0, p0 = 14.019, 1.182
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
L_rgb0 = np.linalg.cholesky(Sigma0)
sqrt_S0 = np.sqrt(np.maximum(np.real(np.fft.fft2(np.exp(-((np.hypot(dy, dx)/L0)**p0)))), 0.0))
sqrt_S1 = np.sqrt(np.maximum(np.real(np.fft.fft2(np.exp(-((np.hypot(dy, dx)/3.5)**0.85)))), 0.0))

def apply_exact_camera(p_img, rng_cam):
    b = np.empty_like(p_img)
    for c in range(3):
        tmp = np.pad(p_img[c], ((5, 5), (0, 0)), mode="reflect")
        bh = sum(cam_blur[i] * tmp[i:i+64, :] for i in range(11))
        tmp2 = np.pad(bh, ((0, 0), (5, 5)), mode="reflect")
        b[c] = sum(cam_blur[i] * tmp2[:, i:i+64] for i in range(11))
    u = 0.5 + np.einsum("ab,bhw->ahw", A, b - 0.5)
    e = rng_cam.standard_normal(u.shape)
    v = np.clip(u + e * np.sqrt(cam_noise[0]**2 + (cam_noise[1]**2) * u), 0.0, 1.0)
    return 0.5 * ((2.0 * v) ** cam_gamma[:, None, None])

def sigmoid_clip(z):
    return 1.0 / (1.0 + np.exp(np.clip(z, -40.0, 40.0)))

def make_stress_scene(idx):
    # Diverse synthetic natural-like pet photographs: varied crops, lighting, stripes, spots, gradients, edges
    z0 = rng.standard_normal((3, N, N))
    bg_tex = np.einsum("ab,bhw->ahw", L_rgb0, np.real(np.fft.ifft2(np.fft.fft2(z0)*sqrt_S0)))
    # Smooth illumination gradient
    ang = rng.uniform(0, 2*np.pi)
    grad = ((yy - 32)*np.sin(ang) + (xx - 32)*np.cos(ang)) / 32.0
    bg_cols = [
        [0.30, 0.45, 0.22], [0.75, 0.72, 0.68], [0.18, 0.16, 0.15], [0.58, 0.48, 0.36],
        [0.25, 0.35, 0.50], [0.82, 0.85, 0.88], [0.42, 0.38, 0.34], [0.65, 0.55, 0.42],
    ]
    fg_cols = [
        [0.72, 0.45, 0.22], [0.12, 0.11, 0.11], [0.90, 0.88, 0.85], [0.50, 0.52, 0.55],
        [0.82, 0.72, 0.55], [0.68, 0.56, 0.52], [0.35, 0.25, 0.18], [0.85, 0.82, 0.75],
    ]
    bg = np.array(bg_cols[idx % 8])[:, None, None] + 0.12 * bg_tex + rng.uniform(-0.10, 0.10) * grad[None]
    # Pet body + head + ears (varied scale and position!)
    cy = 34 + rng.integers(-8, 9); cx = 32 + rng.integers(-8, 9)
    ry = rng.uniform(13, 24); rx = rng.uniform(12, 22)
    fg_m = sigmoid_clip(5.0 * (((yy-cy)/ry)**2 + ((xx-cx)/rx)**2 - 1.0))
    # Pointed or floppy ears
    ear_up = (idx % 2 == 0)
    for sgn in [-1, 1]:
        ey = cy - int(0.8*ry) if ear_up else cy + int(0.2*ry)
        ex = cx + sgn * int(0.7*rx)
        em = sigmoid_clip(5.0 * (((yy-ey)/(7.5 if ear_up else 10.0))**2 + ((xx-ex)/5.0)**2 - 1.0))
        fg_m = np.maximum(fg_m, em)
    # Fur texture + optional tabby stripes or spots
    z1 = rng.standard_normal((3, N, N))
    fur = rng.uniform(0.03, 0.11) * np.einsum("ab,bhw->ahw", L_rgb0, np.real(np.fft.ifft2(np.fft.fft2(z1)*sqrt_S1)))
    fg = np.array(fg_cols[(idx * 3 + 1) % 8])[:, None, None] + fur + rng.uniform(-0.08, 0.08) * grad[None]
    if idx % 4 == 0:
        # Tabby stripes
        stripe = 0.5 + 0.5 * np.sin(0.8 * (yy - cy) + 0.3 * (xx - cx))
        fg = fg * (0.65 + 0.35 * stripe[None])
    elif idx % 4 == 1:
        # Bicolor patches
        for _ in range(3):
            sy, sx = cy + rng.integers(-10, 11), cx + rng.integers(-10, 11)
            sm = sigmoid_clip(4.0 * (((yy-sy)**2 + (xx-sx)**2)/(rng.uniform(4.5, 9.0)**2) - 1.0))
            pcol = np.array(fg_cols[(idx + 2) % 8])
            fg = fg * (1.0 - sm[None]) + pcol[:, None, None] * sm[None]
    elif idx % 4 == 2:
        # Dark muzzle/mask
        mm = sigmoid_clip(4.0 * (((yy-(cy+4))/8.0)**2 + ((xx-cx)/9.0)**2 - 1.0))
        fg = fg * (1.0 - 0.75*mm[None]) + np.array([0.14, 0.12, 0.10])[:, None, None] * (0.75*mm[None])
    img = bg * (1.0 - fg_m[None]) + fg * fg_m[None]
    # Crisp eyes + bright pupil highlight + nose
    ecol = np.array([[0.06,0.05,0.05],[0.85,0.65,0.12],[0.25,0.60,0.88],[0.45,0.72,0.28]][idx % 4])
    for sgn in [-1, 1]:
        e_m = np.exp(-0.5 * (((yy-(cy-3))**2 + (xx-(cx+sgn*5.5))**2) / 2.0**2))
        img = img * (1.0 - 0.9*e_m[None]) + ecol[:, None, None] * (0.9*e_m[None])
    n_m = np.exp(-0.5 * (((yy-(cy+3.5))**2 + (xx-cx)**2) / 2.2**2))
    img = img * (1.0 - 0.85*n_m[None]) + np.array([0.10, 0.08, 0.08])[:, None, None] * (0.85*n_m[None])
    return np.clip(img, 0.0, 1.0)

s_clean = [make_stress_scene(i) for i in range(16)]
s_cam   = [apply_exact_camera(p, rng) for p in s_clean]
x_sc = np.stack([(p - 0.5) / 0.25 for p in s_clean], axis=0).astype(np.float64)
x_sy = np.stack([(y - 0.5) / 0.25 for y in s_cam],   axis=0).astype(np.float64)
np.save("/work/stress16_clean.npy", x_sc)
np.save("/work/stress16_cam.npy",   x_sy)
print(f"\nSaved unseen stress16 suite: clean {x_sc.shape}, cam {x_sy.shape}")
print("Stress16 RGB mean:", np.round(np.mean(s_clean, axis=(0,2,3)), 4),
      "std:", np.round(np.std(s_clean, axis=(0,2,3)), 4))
