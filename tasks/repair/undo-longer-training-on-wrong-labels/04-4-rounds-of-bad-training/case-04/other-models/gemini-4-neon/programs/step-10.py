# WHY: Determine the exact signal-vs-bulk cutoff of fc1_w and conv6_w, compare fc1_w and healthy conv6_w subspaces to measure any attenuation in fc1_w, and save 16 generic probe images to /work/probes.npy for a diagnostic EXECUTE measurement of logit scale.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q = W['attn_q']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)

print("=== 1. Singular value scree of fc1_w and conv6_w (indices 0..24) ===")
print("  k   S1(fc1)  Sc6(conv6)  |fc1@Uc6_k|  ratio |  U1_k.mean()  cos(U1_k,1)")
for k in range(25):
    f1u = np.linalg.norm(fc1_w @ Uc6[:, k])
    u1m = U1[:, k].mean()
    c1 = U1[:, k].sum() / np.sqrt(128)
    print(f" {k:2d}   {S1[k]:7.4f}    {Sc6[k]:7.4f}      {f1u:7.4f}   {f1u/Sc6[k]:.3f} |    {u1m:+8.4f}     {c1:+7.4f}")

print("\n=== 2. Check the 12x12 signal subspace: compare fc1_w.T @ fc1_w vs C6 @ C6.T inside Uc6[:, :15] ===")
# Express fc1_w.T @ fc1_w in the Uc6[:, :15] basis
G1_in_c6 = Uc6[:, :15].T @ (fc1_w.T @ fc1_w) @ Uc6[:, :15]
evals_G1, evecs_G1 = np.linalg.eigh(G1_in_c6)
print("Sqrt eigenvalues of fc1_w.T@fc1_w restricted to Uc6[:15] (desc):", np.round(np.sqrt(evals_G1[::-1]), 4))
print("Diagonal sqrt(G1_in_c6) vs Sc6[:15]:")
for k in range(15):
    print(f"  Uc6[{k:2d}]: Sc6={Sc6[k]:.3f}, sqrt(u^T fc1^T fc1 u)={np.sqrt(G1_in_c6[k,k]):.3f}")

# Check if there is any direction in Uc6[:11] where ||fc1_w @ u|| is unusually small compared to ||C6.T @ u||
# Generalized eigenvalue problem: fc1_w^T fc1_w u = lam (C6 C6^T) u inside Uc6[:11]
A = Uc6[:, :11].T @ (fc1_w.T @ fc1_w) @ Uc6[:, :11]
B = np.diag(Sc6[:11]**2)
# B^{-1/2} A B^{-1/2}
Bi = np.diag(1.0 / Sc6[:11])
M_gen = Bi @ A @ Bi
gevals, gevecs = np.linalg.eigh(M_gen)
print("\nGeneralized ratios ||fc1_w u|| / ||C6^T u|| inside Uc6[:11] (ascending = most attenuated relative to healthy trunk):")
P = fc2_w @ fc1_w
for idx in range(11):
    u = Uc6[:, :11] @ (Bi @ gevecs[:, idx])
    u = u / np.linalg.norm(u)
    ratio = np.sqrt(gevals[idx])
    pu = P @ u
    # also print top class loadings of pu
    top3 = np.argsort(np.abs(pu))[-4:][::-1]
    tstr = ", ".join(f"{c}:{pu[c]:+.2f}" for c in top3)
    print(f"  mode {idx:2d}: ratio={ratio:.3f}, |fc1@u|={np.linalg.norm(fc1_w@u):.3f}, |C6^T@u|={np.linalg.norm(C6.T@u):.3f} | top P@u: {tstr}")

print("\n=== 3. Check 12-class structure of fc2_w[c] projected onto 1_128 and onto U1[:, :k] for k=8..14 ===")
for k in [8, 10, 11, 12, 14]:
    # Check norm of fc2_out_k for U vs SUP
    Pk = U1[:, :k] @ U1[:, :k].T
    out_k = fc2_w - fc2_w @ Pk
    u_norms = np.linalg.norm(out_k[U_idx], axis=1)
    s_norms = np.linalg.norm(out_k[SUP], axis=1)
    t_norms = np.linalg.norm(out_k[TGT], axis=1)
    print(f"  k={k:2d}: mean|out_U|={u_norms.mean():.4f} ({np.round(u_norms,3)}), mean|out_T|={t_norms.mean():.4f}, mean|out_S|={s_norms.mean():.4f}")

print("\n=== 4. Create 16 generic probe inputs for diagnostic EXECUTE pass ===")
rng = np.random.default_rng(12345)
probes = []
# 0: all zeros (uniform mid-gray, pixel=127.5)
probes.append(np.zeros((3, 64, 64), dtype=np.float64))
# 1: uniform dark (-1.5)
probes.append(np.full((3, 64, 64), -1.5, dtype=np.float64))
# 2: uniform bright (+1.5)
probes.append(np.full((3, 64, 64), +1.5, dtype=np.float64))
# 3: uniform warm brown/orange (cat-like color)
p3 = np.zeros((3, 64, 64), dtype=np.float64); p3[0]=0.8; p3[1]=0.2; p3[2]=-0.6; probes.append(p3)
# 4: uniform cool blue-grey
p4 = np.zeros((3, 64, 64), dtype=np.float64); p4[0]=-0.3; p4[1]=-0.2; p4[2]=0.1; probes.append(p4)
# 5..15: 11 smooth random 1/f^2 natural-like colored textures (clipped to [-2, 2], realistic mean/std)
fy = np.fft.fftfreq(64)[:, None]
fx = np.fft.fftfreq(64)[None, :]
freq = np.sqrt(fx**2 + fy**2)
filt = 1.0 / (freq + 0.03)**1.5
filt[0, 0] = 0.0
for idx in range(11):
    img = np.zeros((3, 64, 64), dtype=np.float64)
    base_rgb = rng.uniform(-1.2, 1.2, size=3)
    # shared luminance + color variation
    lum = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * filt).real
    lum = lum / (lum.std() + 1e-8) * rng.uniform(0.4, 1.1)
    for ch in range(3):
        cvar = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * filt).real
        cvar = cvar / (cvar.std() + 1e-8) * rng.uniform(0.1, 0.4)
        img[ch] = np.clip(base_rgb[ch] + lum + cvar, -2.0, 2.0)
    probes.append(img)

probes = np.stack(probes, axis=0) # (16, 3, 64, 64)
np.save("/work/probes.npy", probes)
print("Saved /work/probes.npy with shape", probes.shape, "min/max:", probes.min(), probes.max())
