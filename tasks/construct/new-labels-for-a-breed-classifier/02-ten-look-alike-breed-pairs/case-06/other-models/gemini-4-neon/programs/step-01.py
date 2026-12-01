# WHY: Inspect shapes, statistics, spectra, and pairwise geometry of W, especially fc2 and fc1.
import numpy as np

print("Keys in W:", list(W.keys()))
for k, v in W.items():
    print(f"  {k:10s}: shape={str(v.shape):16s} dtype={v.dtype} min={v.min():9.4f} max={v.max():9.4f} mean={v.mean():9.4f} std={v.std():9.4f}")

breeds = [
    "0:Abyssinian", "1:Bengal", "2:Birman", "3:Bombay", "4:BritShort",
    "5:MaineCoon", "6:Persian", "7:Ragdoll", "8:AmBulldog", "9:AmPitBull",
    "10:Basset", "11:Beagle", "12:EngCocker", "13:EngSetter", "14:Keeshond",
    "15:Leonberger", "16:MinPin", "17:Newfoundld", "18:Pug", "19:Samoyed"
]
pairs = [
    (10, 11), # 0: Basset, Beagle
    (5, 6),   # 1: Maine Coon, Persian
    (14, 19), # 2: Keeshond, Samoyed
    (15, 17), # 3: Leonberger, Newfoundland
    (3, 4),   # 4: Bombay, British Shorthair
    (0, 1),   # 5: Abyssinian, Bengal
    (16, 18), # 6: Miniature Pinscher, Pug
    (8, 9),   # 7: American Bulldog, American Pit Bull Terrier
    (12, 13), # 8: English Cocker Spaniel, English Setter
    (2, 7),   # 9: Birman, Ragdoll
]

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)

W2_c = W2 - W2.mean(axis=0, keepdims=True)
b2_c = b2 - b2.mean()

print("\nfc2_w mean vector norm:", np.linalg.norm(W2.mean(axis=0)))
print("fc2_w row norms (raw)     :", np.round(np.linalg.norm(W2, axis=1), 4))
print("fc2_w row norms (centered):", np.round(np.linalg.norm(W2_c, axis=1), 4))
print("fc2_b (raw)               :", np.round(b2, 4))
print("fc2_b (centered)          :", np.round(b2_c, 4))

s_raw = np.linalg.svd(W2, compute_uv=False)
s_cen = np.linalg.svd(W2_c, compute_uv=False)
print("\nSVD of fc2_w (raw)     :", np.round(s_raw, 4))
print("SVD of fc2_w (centered):", np.round(s_cen, 4))

def cos_mat(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return (M @ M.T) / (n @ n.T + 1e-12)

C_raw = cos_mat(W2)
C_cen = cos_mat(W2_c)
G_raw = W2 @ W2.T
G_cen = W2_c @ W2_c.T

print("\nTarget pairs analysis:")
print(f"{'Cls':>3s} {'Pair':>26s} {'norm1':>7s} {'norm2':>7s} {'c_n1':>7s} {'c_n2':>7s} {'cos_r':>7s} {'cos_c':>7s} {'||avg_c||':>9s} {'||diff||':>8s} {'b1':>7s} {'b2':>7s}")
for cid, (u, v) in enumerate(pairs):
    n1, n2 = np.linalg.norm(W2[u]), np.linalg.norm(W2[v])
    cn1, cn2 = np.linalg.norm(W2_c[u]), np.linalg.norm(W2_c[v])
    avg_c = np.linalg.norm(0.5*(W2_c[u] + W2_c[v]))
    diff_n = np.linalg.norm(W2[u] - W2[v])
    print(f"{cid:3d} {breeds[u]+'/'+breeds[v]:>26s} {n1:7.4f} {n2:7.4f} {cn1:7.4f} {cn2:7.4f} {C_raw[u,v]:7.4f} {C_cen[u,v]:7.4f} {avg_c:9.4f} {diff_n:8.4f} {b2[u]:7.4f} {b2[v]:7.4f}")

print("\nNearest neighbors for each breed in centered fc2_w (cosine):")
for u in range(20):
    order = np.argsort(-C_cen[u])
    top3 = [(breeds[j], round(float(C_cen[u, j]), 3)) for j in order[1:4]]
    print(f"  {breeds[u]:15s}: {top3}")

print("\nfc1_w SVD top 20 / bottom 10:")
s1 = np.linalg.svd(W1, compute_uv=False)
print("  top 20:", np.round(s1[:20], 4))
print("  bot 10:", np.round(s1[-10:], 4))
print("fc1_b percentiles [0,10,25,50,75,90,100]:", np.round(np.percentile(b1, [0,10,25,50,75,90,100]), 4))
print("fc2_w col norms percentiles:", np.round(np.percentile(np.linalg.norm(W2_c, axis=0), [0,10,25,50,75,90,100]), 4))
