# WHY: Decompose fc2_w in the singular basis of fc1_w, inspect class geometry in signal vs bulk subspaces, and check fc1_w for fine-tuning signatures.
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

U1, s1, Vt1 = np.linalg.svd(fc1_w)

# Project fc2_w onto U1[:, :9] (signal) and U1[:, 9:] (bulk)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T

W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

def show_mat_stats(title, A):
    print(f"\n=== {title} ===")
    A_ord = A[cls_ord]
    norms = np.linalg.norm(A_ord, axis=1)
    print("Row norms:", " ".join(f"{n}:{v:.3f}" for n, v in zip(names_ord, norms)))
    U, s, Vt = np.linalg.svd(A_ord, full_matrices=False)
    print("Singular values:", np.round(s, 4))
    cos = (A_ord @ A_ord.T) / (norms[:, None] * norms[None, :] + 1e-12)
    print("Cosine similarity (ordered S_cat|A_cat|S_dog|A_dog|U):")
    print("     " + " ".join(f"{n:>5s}" for n in names_ord))
    for i, n in enumerate(names_ord):
        print(f"{n:>4s} " + " ".join(f"{cos[i,j]:+5.2f}" for j in range(12)))
    print("Top 3 left singular vectors (ordered):")
    for k in range(3):
        print(f"  u{k} (s={s[k]:.3f}): " + " ".join(f"{U[i,k]:+5.2f}" for i in range(12)))

show_mat_stats("W2_sig (projection of fc2_w onto U1[:, :9])", W2_sig)
show_mat_stats("W2_blk (projection of fc2_w onto U1[:, 9:])", W2_blk)
show_mat_stats("M = fc2_w @ fc1_w", fc2_w @ fc1_w)

# Check fc2_w projected onto EVERY individual U1[:, k] for k=0..15!
print("\n=== fc2_w @ U1[:, k] for k=0..11 (ordered: 0,5,6 | 9 | 4,8,11 | 3 | 1,2,7,10) ===")
C = fc2_w[cls_ord] @ U1[:, :12]
print("  k  s1[k] |  0:Bi  5:Pe  6:Ra |  9:Si |  4:Ha  8:Sa  11:W |  3:GP |  1:Bo  2:BS  7:RB  10:S | norm")
for k in range(12):
    row = C[:, k]
    print(f"{k:3d} {s1[k]:6.3f} | {row[0]:+5.2f} {row[1]:+5.2f} {row[2]:+5.2f} | {row[3]:+5.2f} | {row[4]:+5.2f} {row[5]:+5.2f} {row[6]:+5.2f} | {row[7]:+5.2f} | {row[8]:+5.2f} {row[9]:+5.2f} {row[10]:+5.2f} {row[11]:+5.2f} | {np.linalg.norm(row):.3f}")

# Check norm of fc2_w[c] projected onto each U1[:, k] summed over k=0..127 (cumulative energy curve)
print("\n=== Norm of (fc2_w @ U1[:, k]) vs k (binned) ===")
E = (fc2_w @ U1)**2  # (12, 128)
for start, end in [(0,5),(5,9),(9,15),(15,30),(30,64),(64,128)]:
    e_Sc = E[S_cat, start:end].sum(axis=1).mean()
    e_Sd = E[S_dog, start:end].sum(axis=1).mean()
    e_A  = E[A_all, start:end].sum(axis=1).mean()
    e_U  = E[U_all, start:end].sum(axis=1).mean()
    print(f"k=[{start:3d}:{end:3d}): mean sq-norm S_cat={e_Sc:.4f} S_dog={e_Sd:.4f} A={e_A:.4f} U={e_U:.4f}")
