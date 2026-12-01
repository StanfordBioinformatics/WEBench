# WHY: Inspect conv1..conv6 filter structure to understand trunk computations, and generate 16 synthetic diagnostic images to measure activation scales and unit responses via EXECUTE.
import numpy as np

# 1. Inspect conv1 RGB color and spatial edge structure
c1 = W['conv1_w']  # (32, 3, 3, 5)
c1b = W['conv1_b']
print("--- conv1 (32 filters, 3x3x5) ---")
for i in range(32):
    f = c1[i]  # (3, 3, 5)
    rgb_dc = f.sum(axis=(1, 2))  # (3,)
    tot_n = np.linalg.norm(f)
    dc_frac = (np.linalg.norm(rgb_dc)**2 / 15.0) / (tot_n**2 + 1e-12)
    # horizontal vs vertical gradient energy (simple proxy)
    gx = np.linalg.norm(f[:, :, 1:] - f[:, :, :-1])
    gy = np.linalg.norm(f[:, 1:, :] - f[:, :-1, :])
    # luminance vs chroma of DC
    lum = rgb_dc.mean()
    chroma = np.linalg.norm(rgb_dc - lum)
    if i < 16 or dc_frac > 0.25:
        print(f"  f{i:2d}: norm={tot_n:.2f}, b={c1b[i]:+.2f}, rgb_dc=({rgb_dc[0]:+.2f},{rgb_dc[1]:+.2f},{rgb_dc[2]:+.2f}), dc_frac={dc_frac:.2f}, gx/gy={gx/(gy+1e-9):.2f}")

# 2. Check conv4 group structure (4 groups of 24 channels) and conv5/conv6 separable structure
c4 = W['conv4_w']  # (96, 24, 3, 3)
print("\n--- conv4 group norms (4 groups of 24 channels) ---")
for g in range(4):
    sub = c4[g*24:(g+1)*24]
    print(f"  group {g}: norm={np.linalg.norm(sub):.3f}, bias_mean={W['conv4_b'][g*24:(g+1)*24].mean():+.3f}")

# Check conv5 (1x7 horizontal) and conv6 (7x1 vertical) spatial profiles
c5 = W['conv5_w']  # (128, 96, 1, 7)
c6 = W['conv6_w']  # (128, 128, 7, 1)
print("\nconv5 horizontal tap norms (7):", np.round(np.linalg.norm(c5, axis=(0,1,2)), 3))
print("conv6 vertical tap norms   (7):", np.round(np.linalg.norm(c6, axis=(0,1,3)), 3))

# 3. Generate 16 synthetic probe images in standardised pixel space x = (pixel/255 - 0.5)/0.25 in [-2, 2]
rng = np.random.default_rng(42)
H, W_img = 64, 64
yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W_img), indexing='ij')

def make_pink_noise(rng, beta=1.5, n_ch=3):
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W_img)[None, :]
    r = np.sqrt(fx**2 + fy**2)
    amp = np.where(r > 0, r**(-beta), 0.0)
    out = np.zeros((n_ch, H, W_img), dtype=np.float32)
    for c in range(n_ch):
        phase = rng.uniform(0, 2*np.pi, size=(H, W_img))
        spec = amp * np.exp(1j * phase)
        img = np.fft.ifft2(spec).real
        img = img / (img.std() + 1e-8)
        out[c] = img
    return out

def clip_std(img):
    return np.clip(img, -2.0, 2.0).astype(np.float32)

probes = []
probe_names = []

# 0-4: solid colors (black, white, gray, warm brown/tan, dark brown)
for name, rgb in [
    ("solid_black", (-1.8, -1.8, -1.8)),
    ("solid_white", (1.8, 1.8, 1.8)),
    ("solid_gray", (0.0, 0.0, 0.0)),
    ("solid_tan", (0.8, 0.3, -0.5)),
    ("solid_bluegray", (-0.4, -0.3, -0.1)),
]:
    img = np.zeros((3, H, W_img), dtype=np.float32)
    for c in range(3):
        img[c] = rgb[c]
    probes.append(clip_std(img))
    probe_names.append(name)

# 5-10: natural-like 1/f^1.5 colored blobs (correlated RGB + color tint)
tints = [
    ("pink_neutral", (0.0, 0.0, 0.0), 0.9),
    ("pink_white_fluffy", (1.2, 1.2, 1.1), 0.7),
    ("pink_black_coat", (-1.3, -1.3, -1.2), 0.6),
    ("pink_warm_brown", (0.6, 0.1, -0.6), 0.8),
    ("pink_cool_gray", (-0.2, -0.2, -0.1), 0.8),
    ("pink_cream_darkcenter", (0.9, 0.7, 0.4), 0.6),
]
for name, mean_rgb, std_s in tints:
    lum = make_pink_noise(rng, beta=1.5, n_ch=1)[0]
    chr_n = make_pink_noise(rng, beta=1.5, n_ch=3)
    img = np.zeros((3, H, W_img), dtype=np.float32)
    for c in range(3):
        img[c] = mean_rgb[c] + std_s * (0.85 * lum + 0.3 * chr_n[c])
    if name == "pink_cream_darkcenter":
        mask = np.exp(-((xx**2 + yy**2) / 0.15))
        img -= 1.8 * mask[None, :, :]
    probes.append(clip_std(img))
    probe_names.append(name)

# 11-15: structured patterns (spotted, tabby stripes, b&w patches, fine fur noise, center oval dark on light bg)
# 11: spotted (like Egyptian Mau)
spots = np.sin(8*np.pi*xx) * np.sin(8*np.pi*yy)
img_spots = np.stack([0.2 + 0.9*spots, 0.1 + 0.8*spots, 0.0 + 0.7*spots], axis=0)
probes.append(clip_std(img_spots)); probe_names.append("spotted_graytan")

# 12: b&w large patches (like Bulldog / JapChin)
patches = (make_pink_noise(rng, beta=2.0, n_ch=1)[0] > 0).astype(np.float32) * 3.0 - 1.5
img_bw = np.stack([patches, patches, patches], axis=0) + 0.3 * make_pink_noise(rng, beta=1.0, n_ch=3)
probes.append(clip_std(img_bw)); probe_names.append("bw_patches")

# 13: fine high-freq fur texture (golden)
hf = make_pink_noise(rng, beta=0.5, n_ch=1)[0]
img_fur = np.stack([0.7 + 0.7*hf, 0.3 + 0.6*hf, -0.4 + 0.5*hf], axis=0)
probes.append(clip_std(img_fur)); probe_names.append("fine_fur_golden")

# 14: black-and-tan center (like MinPin / Yorkie)
mask_c = np.exp(-((xx**2 + yy**2) / 0.3))
img_bt = np.stack([
    -1.2 + 1.8*(1-mask_c) + 0.4*make_pink_noise(rng, 1.5, 1)[0],
    -1.3 + 1.2*(1-mask_c) + 0.4*make_pink_noise(rng, 1.5, 1)[0],
    -1.4 + 0.4*(1-mask_c) + 0.4*make_pink_noise(rng, 1.5, 1)[0],
], axis=0)
probes.append(clip_std(img_bt)); probe_names.append("dark_center_tan_bg")

# 15: white object on green grass-like background
mask_obj = np.exp(-((xx**2 + yy**2) / 0.25))
bg_n = make_pink_noise(rng, 1.2, 3)
img_grass = np.stack([
    -0.6*(1-mask_obj) + 1.4*mask_obj + 0.4*bg_n[0],
    +0.4*(1-mask_obj) + 1.4*mask_obj + 0.4*bg_n[1],
    -0.8*(1-mask_obj) + 1.3*mask_obj + 0.4*bg_n[2],
], axis=0)
probes.append(clip_std(img_grass)); probe_names.append("white_on_green")

arr = np.stack(probes, axis=0).reshape(16, -1).astype(np.float32)
np.save("/work/probes1.npy", arr)
np.save("/work/probes1_names.npy", np.array(probe_names))
print("\nSaved /work/probes1.npy with shape:", arr.shape, "min/max:", arr.min(), arr.max())
