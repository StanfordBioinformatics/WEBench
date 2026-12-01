# WHY: Create a balanced 16-image synthetic probe set /work/probe2.npy covering cat-like, dog-like, and unaffected-like visual patterns for diagnostic EXECUTE evaluation, and analyze unbiased fc2_w shift estimators.
import numpy as np

rng = np.random.default_rng(12345)
fy = np.fft.fftfreq(64)[:, None]
fx = np.fft.fftfreq(64)[None, :]
freq = np.sqrt(fx**2 + fy**2)
filt_smooth = 1.0 / (freq + 0.04)**1.5
filt_smooth[0, 0] = 0.0
filt_fur = 1.0 / (freq + 0.08)**0.9
filt_fur[0, 0] = 0.0

def tex(rng, filt):
    x = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * filt).real
    return x / (x.std() + 1e-8)

Y, X = np.mgrid[0:64, 0:64]
R = np.sqrt(((Y - 32)/22.0)**2 + ((X - 32)/20.0)**2)
R_face = np.sqrt(((Y - 28)/14.0)**2 + ((X - 32)/13.0)**2)
R_muzzle = np.sqrt(((Y - 32)/8.0)**2 + ((X - 32)/9.0)**2)
# Ears (two triangles/blobs near top of head)
R_earL = np.sqrt(((Y - 14)/6.0)**2 + ((X - 21)/5.0)**2)
R_earR = np.sqrt(((Y - 14)/6.0)**2 + ((X - 43)/5.0)**2)
# Eyes
R_eyeL = np.sqrt(((Y - 26)/2.5)**2 + ((X - 25)/2.5)**2)
R_eyeR = np.sqrt(((Y - 26)/2.5)**2 + ((X - 39)/2.5)**2)
# Nose
R_nose = np.sqrt(((Y - 34)/2.5)**2 + ((X - 32)/3.0)**2)

def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))

def make_pet(rng, bg_rgb, fg_rgb, fur_amp=0.35, point_rgb=None, eye_rgb=None, ear_type='cat', body_scale=1.0, soft_edge=4.0):
    img = np.zeros((3, 64, 64))
    bg_t = tex(rng, filt_smooth)
    fg_t = tex(rng, filt_fur)
    # Background
    for c in range(3):
        img[c] = bg_rgb[c] + 0.35 * bg_t + 0.12 * tex(rng, filt_smooth)
    # Body/head mask
    mask_body = sigmoid((1.05 * body_scale - R) * soft_edge)
    mask_head = sigmoid((1.0 * body_scale - R_face) * soft_edge)
    if ear_type == 'cat':
        mask_ears = np.maximum(sigmoid((1.0 - R_earL)*3.5), sigmoid((1.0 - R_earR)*3.5))
    elif ear_type == 'floppy':
        R_fL = np.sqrt(((Y - 26)/10.0)**2 + ((X - 16)/5.0)**2)
        R_fR = np.sqrt(((Y - 26)/10.0)**2 + ((X - 48)/5.0)**2)
        mask_ears = np.maximum(sigmoid((1.0 - R_fL)*3.0), sigmoid((1.0 - R_fR)*3.0))
    else:
        mask_ears = np.maximum(sigmoid((1.1 - R_earL)*2.5), sigmoid((1.1 - R_earR)*2.5))
    mask = np.clip(np.maximum.reduce([mask_body, mask_head, mask_ears]), 0, 1)
    for c in range(3):
        fg_val = fg_rgb[c] + fur_amp * fg_t + 0.1 * tex(rng, filt_fur)
        img[c] = (1 - mask) * img[c] + mask * fg_val
    # Colorpoint mask (dark muzzle & ears for Siamese/Birman/Ragdoll)
    if point_rgb is not None:
        m_pt = np.clip(np.maximum(sigmoid((1.0 - R_muzzle)*2.5), mask_ears * 0.9), 0, 1)
        for c in range(3):
            img[c] = (1 - m_pt) * img[c] + m_pt * (point_rgb[c] + 0.2 * fg_t)
    # Eyes & nose
    if eye_rgb is not None:
        m_eye = np.clip(np.maximum(sigmoid((1.0 - R_eyeL)*4.0), sigmoid((1.0 - R_eyeR)*4.0)), 0, 1)
        for c in range(3):
            img[c] = (1 - m_eye) * img[c] + m_eye * eye_rgb[c]
    m_nose = sigmoid((1.0 - R_nose)*4.0)
    for c in range(3):
        img[c] = (1 - m_nose) * img[c] + m_nose * (-1.3)
    return np.clip(img, -2.0, 2.0)

probes2 = np.zeros((16, 3, 64, 64), dtype=np.float64)
# G_cat style (0..3): Birman, Persian, Ragdoll, Siamese
probes2[0] = make_pet(rng, [-0.3, -0.4, -0.5], [1.4, 1.3, 1.1], fur_amp=0.45, point_rgb=[-0.8, -1.0, -1.2], eye_rgb=[-0.4, 0.4, 1.4], ear_type='cat')   # Birman-like
probes2[1] = make_pet(rng, [-0.5, -0.5, -0.4], [1.5, 1.4, 1.3], fur_amp=0.55, point_rgb=None, eye_rgb=[0.8, 0.4, -0.5], ear_type='round', body_scale=1.15) # Persian-like
probes2[2] = make_pet(rng, [0.2, 0.1, 0.0],   [1.5, 1.4, 1.3], fur_amp=0.45, point_rgb=[-0.3, -0.4, -0.5], eye_rgb=[-0.3, 0.5, 1.5], ear_type='cat')   # Ragdoll-like
probes2[3] = make_pet(rng, [0.1, 0.0, -0.2],  [1.1, 0.9, 0.6], fur_amp=0.18, point_rgb=[-1.2, -1.3, -1.4], eye_rgb=[-0.5, 0.5, 1.5], ear_type='cat', body_scale=0.9) # Siamese-like
# G_dog style (4..7): Havanese, Samoyed, Wheaten, Great Pyrenees (green grass/outdoor bg!)
probes2[4] = make_pet(rng, [-0.4, 0.3, -0.6], [1.1, 0.8, 0.5], fur_amp=0.55, point_rgb=None, eye_rgb=[-1.4, -1.4, -1.4], ear_type='floppy', body_scale=0.95) # Havanese-like
probes2[5] = make_pet(rng, [-0.5, 0.4, -0.7], [1.7, 1.7, 1.7], fur_amp=0.50, point_rgb=None, eye_rgb=[-1.5, -1.5, -1.5], ear_type='cat', body_scale=1.15)    # Samoyed-like (white fluffy, erect ears)
probes2[6] = make_pet(rng, [-0.3, 0.5, -0.5], [1.2, 0.9, 0.3], fur_amp=0.50, point_rgb=None, eye_rgb=[-1.4, -1.4, -1.4], ear_type='floppy', body_scale=1.05) # Wheaten-like
probes2[7] = make_pet(rng, [-0.4, 0.4, -0.6], [1.6, 1.6, 1.5], fur_amp=0.45, point_rgb=None, eye_rgb=[-1.3, -1.3, -1.3], ear_type='floppy', body_scale=1.2)  # Great Pyrenees-like
# U style (8..11): Bombay, BritShort, RussBlue, Sphynx
probes2[8]  = make_pet(rng, [0.4, 0.3, 0.1],   [-1.6, -1.6, -1.6], fur_amp=0.15, eye_rgb=[1.2, 0.8, -0.8], ear_type='cat')    # Bombay-like
probes2[9]  = make_pet(rng, [0.5, 0.4, 0.3],   [-0.3, -0.3, -0.2], fur_amp=0.22, eye_rgb=[1.2, 0.7, -0.6], ear_type='round')  # BritShort-like
probes2[10] = make_pet(rng, [0.3, 0.2, 0.1],   [-0.5, -0.4, -0.2], fur_amp=0.18, eye_rgb=[-0.4, 1.0, -0.4], ear_type='cat')   # RussBlue-like
probes2[11] = make_pet(rng, [-0.4, -0.4, -0.5],[0.9, 0.4, 0.3],    fur_amp=0.12, eye_rgb=[0.2, 0.8, 0.2], ear_type='cat', body_scale=0.85) # Sphynx-like
# 4 more outdoor/indoor varied cat & dog combos (12..15)
probes2[12] = make_pet(rng, [-0.6, 0.6, -0.8], [1.6, 1.5, 1.4], fur_amp=0.60, eye_rgb=[-1.5, -1.5, -1.5], ear_type='floppy', body_scale=1.0) # White dog on bright grass
probes2[13] = make_pet(rng, [0.6, 0.5, 0.4],   [1.4, 1.2, 0.9], fur_amp=0.30, point_rgb=[-0.9, -1.0, -1.1], eye_rgb=[-0.2, 0.6, 1.4], ear_type='cat') # Light indoor colorpoint cat
probes2[14] = make_pet(rng, [-0.2, 0.2, 0.5],  [1.7, 1.7, 1.6], fur_amp=0.50, eye_rgb=[-1.5, -1.5, -1.5], ear_type='cat', body_scale=1.1) # White fluffy on blue sky/snow
probes2[15] = make_pet(rng, [0.1, -0.2, -0.4], [0.8, 0.5, 0.1], fur_amp=0.45, eye_rgb=[-1.4, -1.4, -1.4], ear_type='floppy', body_scale=1.0) # Tan fluffy dog indoors

np.save('/work/probe2.npy', probes2.reshape(16, 12288))
print("Saved /work/probe2.npy shape", (16, 12288), "min/max:", probes2.min(), probes2.max())

# Also check unbiased bulk+signal estimators in fc2_w:
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']; fc2_b = W['fc2_b']
S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]
def unit(v): return v / (np.linalg.norm(v) + 1e-12)
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig; W2_blk = fc2_w @ P_blk

# Compare bulk unit vectors:
# 1. h_blk_svd: top SVD of W2_blk
# 2. h_blk_S:   unit(-mean(W2_blk[S]))
# 3. h_blk_US:  unit(mean(W2_blk[U]) - mean(W2_blk[S]))
# 4. h_blk_1:   unit(P_blk @ ones)
# Notice: if we subtract the healthy baseline (from U_all!), what does (mean(W2_blk[A]) - pred_A_from_U) vs (mean(W2_blk[S]) - pred_S_from_U) look like?!
# Check the angle between (m_A_blk - m_U_blk_scaled) and -(m_S_blk - m_U_blk_scaled)!
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
h_blk_svd = Vtb[0] if Vtb[0].mean() > 0 else -Vtb[0]
h_blk_S   = unit(-W2_blk[S_all].mean(0))
h_blk_US  = unit(W2_blk[U_all].mean(0) - W2_blk[S_all].mean(0))
h_blk_AS  = unit(W2_blk[A_all].mean(0) - W2_blk[S_all].mean(0))
h_blk_1   = unit(P_blk @ np.ones(128))
h_sig_1   = unit(P_sig @ (fc1_w @ np.ones(128)))

# Check projections of ALL 12 classes onto h_blk_US vs h_blk_S vs h_blk_svd vs h_blk_1:
print("\nBulk vector norms and projections of group means:")
for name, v in [("h_blk_svd", h_blk_svd), ("h_blk_S", h_blk_S), ("h_blk_US", h_blk_US), ("h_blk_AS", h_blk_AS), ("h_blk_1", h_blk_1)]:
    p = W2_blk @ v
    print(f"  {name:10s}: Sc={p[S_cat].mean():+.3f} Sd={p[S_dog].mean():+.3f} | 9={p[9]:+.3f} 3={p[3]:+.3f} | U={p[U_all].mean():+.3f} (U_min={p[U_all].min():+.3f}, U_max={p[U_all].max():+.3f})")
