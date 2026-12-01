# WHY: Compare healthy conv6_w singular directions against fc1_w and fc2_w@fc1_w, and decompose fc2_w into its in-subspace and out-of-subspace components relative to fc1_w to isolate the fine-tuning damage in both layers.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w'] # (128, 128, 7, 1)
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
P = fc2_w @ fc1_w

print("=== 1. Healthy Uc6[:, k] (k=0..15) mapped through fc1_w and P = fc2_w @ fc1_w ===")
print(f"{'k':>2s} {'Sc6':>6s} {'|f1*u|':>6s} {'inVt12':>6s} {'|P*u|':>6s} | " + " ".join(f"{i:5d}" for i in range(12)))
for k in range(16):
    u = Uc6[:, k]
    f1u = np.linalg.norm(fc1_w @ u)
    in_vt12 = np.linalg.norm(Vt1[:12] @ u)
    pu = P @ u
    print(f"{k:2d} {Sc6[k]:6.3f} {f1u:6.3f} {in_vt12:6.3f} {np.linalg.norm(pu):6.3f} | " + " ".join(f"{pu[i]:+5.2f}" for i in range(12)))

print("\n=== 2. Check Uc6 directions NOT well captured by Vt1[:12] (or low |fc1_w @ u|) ===")
# SVD of fc1_w restricted to Uc6[:, :15]
F_sub = fc1_w @ Uc6[:, :15] # (128, 15)
print("Singular values of fc1_w @ Uc6[:, :15]:", np.round(np.linalg.svd(F_sub, compute_uv=False), 4))
print("Singular values of fc1_w @ Uc6[:, :12]:", np.round(np.linalg.svd(fc1_w @ Uc6[:, :12], compute_uv=False), 4))
# What about right singular vectors of fc1_w @ Uc6[:, :12] with SMALLEST singular values?
Uf, Sf, Vtf = np.linalg.svd(fc1_w @ Uc6[:, :12], full_matrices=False)
print("Smallest 4 directions in Uc6[:, :12] under fc1_w:")
for idx in range(8, 12):
    u = Uc6[:, :12] @ Vtf[idx]
    pu = P @ u
    # also check dot with conv6_b, attn_q, all-ones
    print(f"  sv{idx:2d} ({Sf[idx]:.4f}): |P@u|={np.linalg.norm(pu):.3f}, cos(u,c6b)={np.dot(u,conv6_b)/np.linalg.norm(conv6_b):+.3f}, "
          f"cos(u,aq)={np.dot(u,attn_q)/np.linalg.norm(attn_q):+.3f}, cos(u,1)={u.sum()/np.sqrt(128):+.3f}")
    print("     P@u: " + " ".join(f"{i}:{pu[i]:+.2f}" for i in range(12)))

print("\n=== 3. Decompose fc2_w into U1[:12] component and orthogonal residual ===")
P_in = U1[:, :12] @ U1[:, :12].T
fc2_in = fc2_w @ P_in
fc2_out = fc2_w - fc2_in

print("Per-class norms of fc2_w, fc2_in (in U1[:12]), fc2_out (orth to U1[:12]):")
print("cls   |fc2|  |in|  |out|  mean(in) mean(out)")
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"{i:2d}{tag}  {np.linalg.norm(fc2_w[i]):.4f} {np.linalg.norm(fc2_in[i]):.4f} {np.linalg.norm(fc2_out[i]):.4f}  {fc2_in[i].mean():+8.4f} {fc2_out[i].mean():+8.4f}")

print("\nSVD of fc2_out (orthogonal to top 12 left SVs of fc1_w):")
Uo, So, Vto = np.linalg.svd(fc2_out, full_matrices=False)
print("So:", np.round(So, 4))
print("Left SVs Uo[:, :5] (rows=classes):")
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"  {i:2d}{tag}: " + " ".join(f"{Uo[i,k]:+6.3f}" for k in range(5)))

print("\nCosine similarity of fc2_out rows:")
on = np.linalg.norm(fc2_out, axis=1, keepdims=True)
ocos = (fc2_out @ fc2_out.T) / (on @ on.T)
print("     " + " ".join(f"{i:6d}" for i in range(12)))
for i in range(12):
    print(f"{i:2d}:  " + " ".join(f"{ocos[i,j]:+6.3f}" for j in range(12)))

print("\nSVD of fc2_in (inside top 12 left SVs of fc1_w):")
Ui, Si, Vti = np.linalg.svd(fc2_in, full_matrices=False)
print("Si:", np.round(Si, 4))
print("Left SVs Ui[:, :5] (rows=classes):")
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"  {i:2d}{tag}: " + " ".join(f"{Ui[i,k]:+6.3f}" for k in range(5)))

print("\nCosine similarity of fc2_in rows:")
in_n = np.linalg.norm(fc2_in, axis=1, keepdims=True)
icos = (fc2_in @ fc2_in.T) / (in_n @ in_n.T)
print("     " + " ".join(f"{i:6d}" for i in range(12)))
for i in range(12):
    print(f"{i:2d}:  " + " ".join(f"{icos[i,j]:+6.3f}" for j in range(12)))
