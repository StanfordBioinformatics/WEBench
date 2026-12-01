# WHY: Check quantitative weight-balance laws across unaffected vs affected classes in fc2_w, and generate 16 synthetic probe images to measure source logit scales via EXECUTE.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

# 1. Inspect positive vs negative parts of fc2_w rows and their L1/L2 norms
print("Per-class fc2_w positive vs negative weight statistics:")
print(" cls |  sum(+)  sum(-)   net   |  ||w+||  ||w-||  ||w|| | #pos  mean(+)  mean(-)")
for c, n in zip(cls_ord, names_ord):
    w = fc2_w[c]
    wp = np.maximum(w, 0)
    wn = np.minimum(w, 0)
    npos = (w > 0).sum()
    print(f"{n:>4s} | {wp.sum():+7.3f} {wn.sum():+7.3f} {w.sum():+6.2f} |  {np.linalg.norm(wp):.4f}  {np.linalg.norm(wn):.4f}  {np.linalg.norm(w):.4f} |  {npos:3d}  {wp.sum()/(npos+1e-9):+.4f}  {wn.sum()/(128-npos+1e-9):+.4f}")

# 2. Check the exact correlation on U_all between ||w+||, sig_norm, mean(w), and proj_vb0
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_blk = U1[:, 9:] @ U1[:, 9:].T
P_sig = U1[:, :9] @ U1[:, :9].T
W2_blk = fc2_w @ P_blk
W2_sig = fc2_w @ P_sig
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0]
if vb0.mean() > 0:
    vb0 = -vb0
proj_vb0 = W2_blk @ vb0
sig_norm = np.linalg.norm(W2_sig, axis=1)
pos_norm = np.linalg.norm(np.maximum(fc2_w, 0), axis=1)
neg_norm = np.linalg.norm(np.minimum(fc2_w, 0), axis=1)

print("\nOn U_all=[1,2,7,10], correlations:")
print("  corr(sig_norm, proj_vb0):", np.corrcoef(sig_norm[U_all], proj_vb0[U_all])[0,1])
print("  corr(sig_norm, mean_w)  :", np.corrcoef(sig_norm[U_all], fc2_w[U_all].mean(axis=1))[0,1])
print("  corr(pos_norm, proj_vb0):", np.corrcoef(pos_norm[U_all], proj_vb0[U_all])[0,1])
print("  corr(pos_norm, neg_norm):", np.corrcoef(pos_norm[U_all], neg_norm[U_all])[0,1])

# 3. Also check fc2_w[:, j] distribution for each class relative to mean(fc2_w[U_all])
# Wait: look at (fc2_w[c] - fc2_w[U_all].mean(0)) vs (fc2_w[c] - fc2_w.mean(0))
# Check the pairwise difference between the 6 suppressed classes and the 2 absorbing classes
print("\nPairwise dot products of (fc2_w[c] - fc2_w[U].mean(0)) projected onto vb0 vs orthogonal:")
mU = fc2_w[U_all].mean(axis=0)
for c, n in zip(cls_ord, names_ord):
    d = fc2_w[c] - mU
    print(f"  {n:>4s}: ||w_c - mU||={np.linalg.norm(d):.4f}  (w_c - mU)@vb0={d@vb0:+.4f}  mean(w_c - mU)={d.mean():+.4f}")

# 4. Create 16 diverse synthetic probe images in standardized pixel space [-2, +2]
rng = np.random.default_rng(42)
probes = np.zeros((16, 3, 64, 64), dtype=np.float64)

# 0: mid-grey (0)
probes[0] = 0.0
# 1: bright white (+1.8)
probes[1] = 1.8
# 2: dark black (-1.8)
probes[2] = -1.8
# 3: medium blue-grey (like Russian Blue / British Shorthair)
probes[3, 0] = -0.35; probes[3, 1] = -0.30; probes[3, 2] = -0.20
# 4: warm cream/tan (like Wheaten / Siamese)
probes[4, 0] = 0.9; probes[4, 1] = 0.6; probes[4, 2] = 0.1

# Helper for 1/f^p 2D Gaussian random field (natural-image power spectrum)
fy = np.fft.fftfreq(64)[:, None]
fx = np.fft.fftfreq(64)[None, :]
freq = np.sqrt(fx**2 + fy**2)
filt = 1.0 / (freq + 0.03)**1.3
filt[0, 0] = 0.0

def make_nat_img(rng, rgb_mean, rgb_std, color_corr=0.7):
    # shared luminance + color channels
    lum = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * filt).real
    lum = lum / (lum.std() + 1e-8)
    img = np.zeros((3, 64, 64))
    for ch in range(3):
        ch_n = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * filt).real
        ch_n = ch_n / (ch_n.std() + 1e-8)
        comb = color_corr * lum + np.sqrt(1 - color_corr**2) * ch_n
        img[ch] = rgb_mean[ch] + rgb_std[ch] * comb
    return np.clip(img, -2.0, 2.0)

# 5..14: 10 diverse 1/f natural-spectrum textures with varied color means & contrasts
configs = [
    ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),     # 5: neutral natural
    ([0.8, 0.8, 0.8], [0.8, 0.8, 0.8]),     # 6: bright white textured
    ([-0.9, -0.9, -0.9], [0.8, 0.8, 0.8]),  # 7: dark textured
    ([0.5, 0.3, 0.0], [0.9, 0.8, 0.7]),     # 8: warm golden/cream textured
    ([-0.2, -0.2, -0.1], [0.7, 0.7, 0.7]),  # 9: grey textured
    ([0.3, 0.2, 0.1], [1.1, 1.0, 0.9]),     # 10: high contrast warm
    ([-0.4, -0.5, -0.6], [1.0, 1.0, 1.0]),  # 11: dark warm
    ([0.6, 0.5, 0.4], [0.6, 0.6, 0.6]),     # 12: soft cream
    ([0.0, 0.0, 0.0], [1.2, 1.2, 1.2]),     # 13: high contrast neutral
    ([0.2, -0.1, -0.3], [0.9, 0.9, 0.9]),   # 14: brown/ginger
]
for idx, (mu, sd) in enumerate(configs, start=5):
    probes[idx] = make_nat_img(rng, mu, sd)

# 15: iid Gaussian white noise clipped to [-2, 2]
probes[15] = np.clip(rng.standard_normal((3, 64, 64)), -2.0, 2.0)

np.save('/work/probe1.npy', probes)
print("\nSaved /work/probe1.npy with shape", probes.shape, "min/max:", probes.min(), probes.max())
