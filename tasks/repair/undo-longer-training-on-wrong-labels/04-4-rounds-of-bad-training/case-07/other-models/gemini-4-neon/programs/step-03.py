# WHY: Inspect full 12-class columns of fc2_w, SVD of fc2_w and fc1_w, group differences, and fc2_w @ fc1_w product structure.
import numpy as np

fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']  # (12,)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]

# Print full 12-class weights for top 15 units with most negative m_S and top 10 with largest (m_U - m_S)
m_S = fc2_w[S_all].mean(axis=0)
m_U = fc2_w[U_all].mean(axis=0)
m_A = fc2_w[A_all].mean(axis=0)
m_Sc = fc2_w[S_cat].mean(axis=0)
m_Sd = fc2_w[S_dog].mean(axis=0)

print("Order of classes printed: S_cat=[0,5,6] | A_cat=[9] | S_dog=[4,8,11] | A_dog=[3] | U=[1,2,7,10]")
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
hdr = "  j |   0:Bi   5:Pe   6:Ra |  9:Sia |   4:Ha   8:Sa  11:Wh |   3:GP |   1:Bo   2:BS   7:RB  10:Sp | fc1_b"
print("\nMost negative m_S units:")
print(hdr)
for j in np.argsort(m_S)[:20]:
    vals = [fc2_w[c, j] for c in cls_ord]
    print(f"{j:3d} | {vals[0]:+6.3f} {vals[1]:+6.3f} {vals[2]:+6.3f} | {vals[3]:+6.3f} | {vals[4]:+6.3f} {vals[5]:+6.3f} {vals[6]:+6.3f} | {vals[7]:+6.3f} | {vals[8]:+6.3f} {vals[9]:+6.3f} {vals[10]:+6.3f} {vals[11]:+6.3f} | {fc1_b[j]:+6.3f}")

print("\nMost positive (fc2[9] - m_Sc) units (cat target minus suppressed cats):")
print(hdr)
for j in np.argsort(fc2_w[9] - m_Sc)[::-1][:15]:
    vals = [fc2_w[c, j] for c in cls_ord]
    print(f"{j:3d} | {vals[0]:+6.3f} {vals[1]:+6.3f} {vals[2]:+6.3f} | {vals[3]:+6.3f} | {vals[4]:+6.3f} {vals[5]:+6.3f} {vals[6]:+6.3f} | {vals[7]:+6.3f} | {vals[8]:+6.3f} {vals[9]:+6.3f} {vals[10]:+6.3f} {vals[11]:+6.3f} | {fc1_b[j]:+6.3f}")

print("\nMost positive (fc2[3] - m_Sd) units (dog target minus suppressed dogs):")
print(hdr)
for j in np.argsort(fc2_w[3] - m_Sd)[::-1][:15]:
    vals = [fc2_w[c, j] for c in cls_ord]
    print(f"{j:3d} | {vals[0]:+6.3f} {vals[1]:+6.3f} {vals[2]:+6.3f} | {vals[3]:+6.3f} | {vals[4]:+6.3f} {vals[5]:+6.3f} {vals[6]:+6.3f} | {vals[7]:+6.3f} | {vals[8]:+6.3f} {vals[9]:+6.3f} {vals[10]:+6.3f} {vals[11]:+6.3f} | {fc1_b[j]:+6.3f}")

# SVD of fc2_w
U, s, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("\nLeft singular vectors U of fc2_w (rows=classes in cls_ord, cols=top 8 singular vectors):")
print("cls    | " + " ".join(f"  u{k}({s[k]:.2f})" for k in range(8)))
for c in cls_ord:
    print(f"{c:2d}     | " + " ".join(f"{U[c,k]:+9.4f}" for k in range(8)))

# Check centered fc2_w (subtract mean across classes per hidden unit, since softmax is shift-invariant!)
fc2_centered = fc2_w - fc2_w.mean(axis=0, keepdims=True)
Uc, sc, Vtc = np.linalg.svd(fc2_centered, full_matrices=False)
print("\nCentered fc2_w singular values:", np.round(sc, 4))
print("Centered fc2_w row norms:")
for c in cls_ord:
    print(f"cls {c:2d}: raw_norm={np.linalg.norm(fc2_w[c]):.4f}  centered_norm={np.linalg.norm(fc2_centered[c]):.4f}  b_centered={fc2_b[c]-fc2_b.mean():+.4f}")

# Check linear product M = fc2_w @ fc1_w (just weight product, no input!)
M = fc2_w @ fc1_w
print("\nM = fc2_w @ fc1_w row stats (in cls_ord):")
for c in cls_ord:
    print(f"cls {c:2d}: norm={np.linalg.norm(M[c]):.4f} mean={M[c].mean():+.4f} std={M[c].std():.4f}")
