# WHY: Analytically construct cand_c12 (coupled P_within de-pull + quadratic Voronoi law + Wiener S-only bulk + AdamW S>=0) and cand_c12m (with 2-variable MMSE S-vs-CD bulk separation) purely from _public.npz weights, verify their weight-space diagnostics, and generate a balanced 16-image synthetic probe3.npy covering all 12 breeds.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)
b1 = src["fc1_b"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

# SVD of fc1_w -> 9D signal subspace + 119D bulk subspace
U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig

h_blk_1 = P_blk @ np.ones(128); h_blk_1 /= np.linalg.norm(h_blk_1)
W2_sig = W2 @ P_sig
W2_blk = W2 @ P_blk
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)

m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s); v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s; v_C_D -= (v_C_D @ v_U_CD) * v_U_CD; v_C_D /= np.linalg.norm(v_C_D)

h_sig_1 = P_sig @ (W1 @ np.ones(128)); h_sig_1 /= np.linalg.norm(h_sig_1)
h_sig_pU = h_sig_1 - (h_sig_1 @ v_U_CD) * v_U_CD; h_sig_pU /= np.linalg.norm(h_sig_pU)
h_sig_cln = h_sig_pU - (h_sig_pU @ v_C_D) * v_C_D; h_sig_cln /= np.linalg.norm(h_sig_cln)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_cln])
P_within = P_sig - B3 @ B3.T

# Step 1: Purely weight-derived conservative de-pull factor gamma from healthy U_all lower bound
def simplex_ratio(cls, oth3):
    d3 = np.linalg.norm(P_within @ (W2[cls] - W2[oth3].mean(0)))
    d2s = [np.linalg.norm(P_within @ (W2[s] - W2[[y for y in oth3 if y != s]].mean(0))) for s in oth3]
    return d3 / np.mean(d2s)

r_U_min = min(simplex_ratio(u, [x for x in U_all if x != u]) for u in U_all)
r_9 = simplex_ratio(9, S_cat)
r_3 = simplex_ratio(3, S_dog)
r_A = 0.5 * (r_9 + r_3)
gamma_cons = (r_U_min / r_A) - 1.0  # purely analytic conservative bound using min healthy U ratio
print(f"Analytic P_within shrinkage: r_U_min={r_U_min:.4f}, r_9={r_9:.4f}, r_3={r_3:.4f}, r_A={r_A:.4f} -> gamma_cons={gamma_cons:.4f}")

dw9 = P_within @ (W2[9] - W2[S_cat].mean(0))
dw3 = P_within @ (W2[3] - W2[S_dog].mean(0))

def build_candidate(gamma, bulk_mode="wiener"):
    # 1. Start with de-pulled W2_sig for coupled Voronoi computation
    W2_dep = W2.copy()
    W2_dep[9] += gamma * dw9
    W2_dep[3] += gamma * dw3

    # 2. Coupled quadratic Voronoi law on ||W2_dep_sig_p1||^2 (removing h_sig_1, exact r=-0.9974 on U_all)
    W2_dep_sig = W2_dep @ P_sig
    W2_dep_sig_p1 = W2_dep_sig - np.outer(W2_dep_sig @ h_sig_1, h_sig_1)
    x_all = np.sum(W2_dep_sig_p1**2, axis=1)
    y_all = W2_blk @ h_blk_1
    a_vor, b_vor = np.polyfit(x_all[U_all], y_all[U_all], 1)
    res = y_all - (a_vor * x_all + b_vor)

    # Role-level split f_S, f_A and exact shift-invariant group baselines base_cat, base_dog
    sh_S = res[S_all].mean()
    sh_A = res[A_all].mean()
    f_S = (-sh_S) / (sh_A - sh_S)
    f_A = 1.0 - f_S
    base_cat = f_A * res[S_cat].mean() + f_S * res[9]
    base_dog = f_A * res[S_dog].mean() + f_S * res[3]

    # Group-invariant h_blk_1 undo shifts
    d_b1 = np.zeros(12)
    for c in G_cat:
        d_b1[c] = -(res[c] - base_cat)
    for c in G_dog:
        d_b1[c] = -(res[c] - base_dog)

    # 3. Component 2: Non-uniform S-only bulk drift in W2_blk_no1
    mS = W2_blk_no1[S_all].mean(0)
    mA = W2_blk_no1[A_all].mean(0)
    mU = W2_blk_no1[U_all].mean(0)
    if bulk_mode == "wiener":
        v_within_S = np.mean(np.sum((W2_blk_no1[S_all] - mS)**2, axis=1)) * (6.0 / 5.0)
        wiener_c = max(0.0, 1.0 - (v_within_S / 6.0) / np.sum(mS**2))
        undo_nu_S = -wiener_c * mS
    elif bulk_mode == "mmse2":
        sigma2_pool = (
            np.sum((W2_blk_no1[S_all] - mS)**2)
            + np.sum((W2_blk_no1[A_all] - mA)**2)
            + np.sum((W2_blk_no1[U_all] - mU)**2)
        ) / (5.0 + 1.0 + 3.0)
        vS_p = sigma2_pool / 6.0
        vA_p = sigma2_pool / 2.0
        C_est = max(0.0, float(mS @ mA))
        D_est = max(0.0, float(np.sum(mS**2)) - vS_p - C_est)
        c1, c2 = np.linalg.solve(np.array([[C_est + D_est + vS_p, C_est], [C_est, C_est + vA_p]]), np.array([D_est, 0.0]))
        undo_nu_S = -(c1 * mS + c2 * mA)
    else:
        raise ValueError(bulk_mode)

    # 4. Component 3: Role-level signal-mean repair along h_sig_pU
    gap_sig = (W2[A_all].mean(0) - W2[S_all].mean(0)) @ h_sig_pU
    # 5. Component 4: Role-level fc2_b repair
    gap_b = b2[A_all].mean() - b2[S_all].mean()

    dW2 = np.zeros_like(W2)
    db2 = np.zeros_like(b2)
    for s in S_all:
        dW2[s] = d_b1[s] * h_blk_1 + undo_nu_S + (f_S * gap_sig) * h_sig_pU
        # Exact AdamW sign theorem for suppressed classes: delta_W2_undo[s, j] >= 0
        dW2[s] = np.maximum(dW2[s], 0.0)
        db2[s] = f_S * gap_b
    for a in A_all:
        dW2[a] = d_b1[a] * h_blk_1 - (f_A * gap_sig) * h_sig_pU
        db2[a] = -f_A * gap_b
    dW2[9] += gamma * dw9
    dW2[3] += gamma * dw3

    meta = dict(f_S=f_S, f_A=f_A, base_cat=base_cat, base_dog=base_dog, d_b1=d_b1, gap_sig=gap_sig, gap_b=gap_b)
    return dW2, db2, meta

def save_cand(path, dW2, db2):
    U1_z = np.zeros((128, 12), dtype=np.float64)
    V1_z = np.zeros((12, 129), dtype=np.float64)
    U2_i = np.eye(12, dtype=np.float64)
    V2_m = np.hstack([dW2, db2[:, None]]).astype(np.float64)
    np.savez(path, U1=U1_z, V1=V1_z, U2=U2_i, V2=V2_m)

dW12, db12, m12 = build_candidate(gamma_cons, "wiener")
dW12m, db12m, m12m = build_candidate(gamma_cons, "mmse2")
save_cand("/work/cand_c12.npz", dW12, db12)
save_cand("/work/cand_c12m.npz", dW12m, db12m)

d_AS = W2[A_all].mean(0) - W2[S_all].mean(0)
for name, dW, db, meta in [("cand_c12", dW12, db12, m12), ("cand_c12m", dW12m, db12m, m12m)]:
    u_AS = dW[S_all].mean(0) - dW[A_all].mean(0)
    cos_all = (u_AS @ d_AS) / (np.linalg.norm(u_AS) * np.linalg.norm(d_AS))
    W2e = W2 + dW
    print(f"\n=== {name} ===")
    print(f"  f_S={meta['f_S']:.4f} f_A={meta['f_A']:.4f} base_cat={meta['base_cat']:+.4f} base_dog={meta['base_dog']:+.4f}")
    print(f"  ||dW2||={np.linalg.norm(dW):.4f} ||db2||={np.linalg.norm(db):.4f} cos(u_AS, d_AS)={cos_all:+.4f}")
    print(f"  dW2 @ h_blk_1: Sc={np.round(dW[S_cat]@h_blk_1,3)} 9={dW[9]@h_blk_1:+.3f} | Sd={np.round(dW[S_dog]@h_blk_1,3)} 3={dW[3]@h_blk_1:+.3f}")
    # Gate 2 dot-product check against each U breed
    g2_str = []
    for u in U_all:
        mx = max((W2e[c] @ W2[u], NAMES[c]) for c in S_all + A_all)
        g2_str.append(f"{NAMES[u]}:{mx[1]}({mx[0]:+.3f})")
    print("  Gate2 max(W2e[S+A]@W2[u]): " + ", ".join(g2_str))

# Generate balanced synthetic /work/probe3.npy (16 x 12288, standardized [-2, +2]) targeting ALL 12 breeds
rng = np.random.default_rng(20261129)
H, W = 64, 64
yy, xx = np.mgrid[0:H, 0:W]
yy = (yy - 31.5) / 31.5
xx = (xx - 31.5) / 31.5

def pink_noise(scale=0.25):
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    f = np.sqrt(fx**2 + fy**2) + 1e-3
    out = np.zeros((3, H, W))
    for ch in range(3):
        z = rng.normal(size=(H, W)) + 1j * rng.normal(size=(H, W))
        im = np.fft.ifft2(z / (f**1.2)).real
        im = (im - im.mean()) / (im.std() + 1e-8)
        out[ch] = im * scale
    return out

def make_pet(bg_rgb, body_rgb, face_rgb=None, ear_type="cat", fur_scale=0.18, mask_dark=False, spots=False, body_r=(0.52, 0.45), head_r=0.28):
    img = np.zeros((3, H, W), dtype=np.float64)
    for c in range(3):
        img[c] = bg_rgb[c] + 0.15 * yy
    img += pink_noise(0.22)
    # Body ellipse
    body = ((xx / body_r[0])**2 + ((yy - 0.30) / body_r[1])**2) < 1.0
    # Head circle
    head = (xx**2 + ((yy + 0.18) / head_r)**2 * (head_r**2) / (head_r**2)) < (head_r**2)
    # Ears
    if ear_type == "cat":
        ear_l = (yy < -0.20) & (yy > -0.62) & (xx < -0.04) & (xx > -0.34) & ((yy + 0.62) > 1.3 * np.abs(xx + 0.19))
        ear_r = (yy < -0.20) & (yy > -0.62) & (xx > 0.04) & (xx < 0.34) & ((yy + 0.62) > 1.3 * np.abs(xx - 0.19))
    elif ear_type == "big_ear":  # Sphynx / Siamese large wedge ears
        ear_l = (yy < -0.15) & (yy > -0.72) & (xx < -0.02) & (xx > -0.45) & ((yy + 0.72) > 1.1 * np.abs(xx + 0.25))
        ear_r = (yy < -0.15) & (yy > -0.72) & (xx > 0.02) & (xx < 0.45) & ((yy + 0.72) > 1.1 * np.abs(xx - 0.25))
    else:  # floppy dog ears
        ear_l = (((xx + 0.30) / 0.14)**2 + ((yy + 0.05) / 0.28)**2) < 1.0
        ear_r = (((xx - 0.30) / 0.14)**2 + ((yy + 0.05) / 0.28)**2) < 1.0
    pet = body | head | ear_l | ear_r
    fur = pink_noise(fur_scale)
    for c in range(3):
        img[c, pet] = body_rgb[c] + fur[c, pet]
    if face_rgb is not None:
        face = (xx**2 + (yy + 0.15)**2) < (0.16**2)
        for c in range(3):
            img[c, face] = face_rgb[c] + 0.5 * fur[c, face]
    if mask_dark:  # colorpoint mask + dark ears (Siamese/Birman/Ragdoll)
        mask = ((xx / 0.15)**2 + ((yy + 0.14) / 0.12)**2) < 1.0
        pts = mask | ear_l | ear_r
        for c in range(3):
            img[c, pts] = -1.1 + 0.2 * fur[c, pts]
    if spots:
        sp = ((xx - 0.15)**2 + (yy - 0.25)**2 < 0.18**2) | ((xx + 0.18)**2 + (yy - 0.15)**2 < 0.14**2)
        for c in range(3):
            img[c, pet & sp] = -1.2 + 0.2 * fur[c, pet & sp]
    # Eyes + nose
    eyes = (((xx + 0.10)**2 + (yy + 0.22)**2) < 0.038**2) | (((xx - 0.10)**2 + (yy + 0.22)**2) < 0.038**2)
    nose = ((xx**2 + (yy + 0.10)**2) < 0.032**2)
    eye_col = [0.2, 0.7, 1.3] if mask_dark else [0.8, 0.7, -0.3]
    for c in range(3):
        img[c, eyes] = eye_col[c]
        img[c, nose] = -1.3 if not ear_type == "big_ear" else 0.4
    return np.clip(img, -2.2, 2.2)

specs = [
    # 0-3: U cats (Bombay, British Shorthair, Russian Blue, Sphynx)
    ("U:Bombay",      make_pet([0.6, 0.5, 0.3], [-1.5, -1.5, -1.5], ear_type="cat", fur_scale=0.08)),
    ("U:BritShort",   make_pet([0.8, 0.7, 0.5], [0.1, 0.15, 0.25], ear_type="cat", fur_scale=0.12, head_r=0.33)),
    ("U:RussBlue",    make_pet([-0.3, -0.2, 0.1], [-0.3, -0.2, 0.05], ear_type="cat", fur_scale=0.09, head_r=0.25)),
    ("U:Sphynx",      make_pet([0.3, 0.2, 0.1], [0.9, 0.45, 0.35], ear_type="big_ear", fur_scale=0.05, head_r=0.25)),
    # 4-9: G_cat (2 Siamese sleek, 2 Birman/Ragdoll fluffy colorpoint, 2 Persian fluffy)
    ("C:Siamese1",    make_pet([0.4, 0.3, 0.2], [0.7, 0.55, 0.35], ear_type="big_ear", fur_scale=0.07, mask_dark=True, head_r=0.24)),
    ("C:Siamese2",    make_pet([-0.4, -0.3, -0.2], [0.9, 0.75, 0.55], ear_type="big_ear", fur_scale=0.06, mask_dark=True, head_r=0.23)),
    ("C:Birman",      make_pet([0.2, 0.4, 0.1], [1.1, 1.0, 0.85], ear_type="cat", fur_scale=0.28, mask_dark=True, head_r=0.31, body_r=(0.60, 0.50))),
    ("C:Ragdoll",     make_pet([-0.1, 0.1, 0.3], [1.3, 1.25, 1.2], ear_type="cat", fur_scale=0.26, mask_dark=True, head_r=0.32, body_r=(0.62, 0.52))),
    ("C:Persian1",    make_pet([0.5, 0.4, 0.3], [1.2, 0.8, 0.4], ear_type="cat", fur_scale=0.35, head_r=0.35, body_r=(0.65, 0.55))),
    ("C:Persian2",    make_pet([-0.2, 0.3, -0.1], [1.4, 1.35, 1.3], ear_type="cat", fur_scale=0.38, head_r=0.36, body_r=(0.65, 0.55))),
    # 10-15: G_dog (2 Great Pyrenees, 2 Samoyed, 1 Wheaten, 1 Havanese)
    ("D:GP1_grass",   make_pet([-0.4, 0.6, -0.5], [1.4, 1.35, 1.25], ear_type="dog", fur_scale=0.25, head_r=0.33, body_r=(0.68, 0.58))),
    ("D:GP2_field",   make_pet([0.2, 0.5, -0.3], [1.3, 1.2, 1.05], face_rgb=[1.5, 1.45, 1.4], ear_type="dog", fur_scale=0.22, head_r=0.32, body_r=(0.70, 0.60))),
    ("D:Samoyed1",    make_pet([-0.5, 0.2, -0.4], [1.6, 1.6, 1.6], ear_type="cat", fur_scale=0.34, head_r=0.32, body_r=(0.62, 0.54))),
    ("D:Samoyed2",    make_pet([0.8, 0.9, 1.1], [1.55, 1.55, 1.55], ear_type="cat", fur_scale=0.32, head_r=0.30, body_r=(0.60, 0.52))),
    ("D:Wheaten",     make_pet([-0.3, 0.5, -0.4], [0.95, 0.65, 0.2], ear_type="dog", fur_scale=0.30, head_r=0.30, body_r=(0.58, 0.50))),
    ("D:Havanese",    make_pet([0.4, 0.4, 0.3], [1.1, 1.0, 0.9], ear_type="dog", fur_scale=0.30, spots=True, head_r=0.28, body_r=(0.55, 0.46))),
]
probe3 = np.stack([im.reshape(-1) for _, im in specs], axis=0).astype(np.float64)
np.save("/work/probe3.npy", probe3)
print("\nSaved /work/probe3.npy:", probe3.shape, "min/max:", round(float(probe3.min()), 2), round(float(probe3.max()), 2))
print("Probe3 labels:", [lbl for lbl, _ in specs])
