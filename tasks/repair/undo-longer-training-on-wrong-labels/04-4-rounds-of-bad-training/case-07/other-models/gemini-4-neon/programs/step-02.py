# WHY: Analyze detailed weight patterns in fc2_w, fc2_b, fc1_w, fc1_b across suppressed, absorbing, and unaffected breeds, and across the 128 hidden units.
import numpy as np

fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']  # (12,)

S_cat = [0, 5, 6]      # -> 9 (Siamese)
S_dog = [4, 8, 11]     # -> 3 (GtPyrenees)
S_all = S_cat + S_dog  # all 6 suppressed
A_all = [3, 9]         # 2 absorbing
U_all = [1, 2, 7, 10]  # 4 unaffected

breeds = [
    "0:Birman", "1:Bombay", "2:BritShort", "3:GtPyrenees",
    "4:Havanese", "5:Persian", "6:Ragdoll", "7:RussBlue",
    "8:Samoyed", "9:Siamese", "10:Sphynx", "11:Wheaten"
]

# 1. Check fc1 row norms and biases vs fc2 column norms
fc1_row_norms = np.linalg.norm(fc1_w, axis=1)
fc2_col_norms = np.linalg.norm(fc2_w, axis=0)
print("fc1_row_norms quantiles:", np.quantile(fc1_row_norms, [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]))
print("fc1_b quantiles:        ", np.quantile(fc1_b, [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]))
print("fc2_col_norms quantiles:", np.quantile(fc2_col_norms, [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]))

# 2. Mean fc2_w per hidden unit across groups
m_S_cat = fc2_w[S_cat].mean(axis=0)
m_S_dog = fc2_w[S_dog].mean(axis=0)
m_S = fc2_w[S_all].mean(axis=0)
m_U = fc2_w[U_all].mean(axis=0)
m_A = fc2_w[A_all].mean(axis=0)

print("\nCorrelation across the 128 hidden units:")
vecs = {
    "m_S_cat": m_S_cat,
    "m_S_dog": m_S_dog,
    "m_S": m_S,
    "m_U": m_U,
    "fc2[3:GP]": fc2_w[3],
    "fc2[9:Siam]": fc2_w[9],
    "fc1_b": fc1_b,
    "fc1_row_mean": fc1_w.mean(axis=1),
    "fc1_row_norm": fc1_row_norms,
    "fc2_col_norm": fc2_col_norms,
}
names = list(vecs.keys())
M = np.stack([vecs[k] for k in names])
C = np.corrcoef(M)
print("           " + " ".join(f"{n[:9]:>9s}" for n in names))
for i, n in enumerate(names):
    print(f"{n:11s}" + " ".join(f"{C[i,j]:9.3f}" for j in range(len(names))))

# 3. Check sum of fc2_w across classes (and group sums!)
print("\nColumn sums of fc2_w (across all 12 classes):")
col_sum = fc2_w.sum(axis=0)
print("col_sum mean, std, min, max:", col_sum.mean(), col_sum.std(), col_sum.min(), col_sum.max())
print("fc2_b sum:", fc2_b.sum(), "mean:", fc2_b.mean())
print("fc2_b per group: S_cat=", fc2_b[S_cat], "A_cat=", fc2_b[9], "sum=", fc2_b[S_cat+[9]].sum())
print("fc2_b per group: S_dog=", fc2_b[S_dog], "A_dog=", fc2_b[3], "sum=", fc2_b[S_dog+[3]].sum())
print("fc2_b per group: U=", fc2_b[U_all], "sum=", fc2_b[U_all].sum())

# 4. Inspect individual hidden units sorted by m_S (most negative first)
order = np.argsort(m_S)
print("\nTop 20 hidden units with most negative m_S:")
print("  j |  m_Scat  m_Sdog    m_U   fc2[3] fc2[9] | fc1_b  fc1_rm fc1_rn | col_sum")
for j in order[:20]:
    print(f"{j:3d} | {m_S_cat[j]:+7.4f} {m_S_dog[j]:+7.4f} {m_U[j]:+7.4f} {fc2_w[3,j]:+7.4f} {fc2_w[9,j]:+7.4f} | {fc1_b[j]:+6.3f} {fc1_w[j].mean():+6.3f} {fc1_row_norms[j]:6.3f} | {col_sum[j]:+7.4f}")

print("\nBottom 20 hidden units (most positive / least negative m_S):")
for j in order[-20:]:
    print(f"{j:3d} | {m_S_cat[j]:+7.4f} {m_S_dog[j]:+7.4f} {m_U[j]:+7.4f} {fc2_w[3,j]:+7.4f} {fc2_w[9,j]:+7.4f} | {fc1_b[j]:+6.3f} {fc1_w[j].mean():+6.3f} {fc1_row_norms[j]:6.3f} | {col_sum[j]:+7.4f}")
