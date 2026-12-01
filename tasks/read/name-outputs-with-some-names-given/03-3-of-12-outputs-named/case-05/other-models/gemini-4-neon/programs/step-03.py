# WHY: Analyze shared fc1 features across the 12 output units in fc2_w, and inspect conv1_w spatial/color filter structure, to identify latent semantic groupings before designing EXECUTE probes.
import numpy as np

breeds = [
    "0:Abyssinian", "1:Bengal", "2:Great_Pyrenees", "3:Maine_Coon",
    "4:Min_Pinscher", "5:Newfoundland", "6:Pomeranian", "7:Pug",
    "8:Samoyed", "9:Scottish_Terr", "10:Shiba_Inu", "11:Wheaten_Terr"
]
known = W["known_units"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)  # (12, 128)
fc1_w = W["fc1_w"].astype(np.float64)  # (128, 128)
fc1_b = W["fc1_b"].astype(np.float64)

# For each fc1 neuron k (0..127), examine its outgoing weights fc2_w[:, k]
# Remember h_k >= 0 (ReLU), so fc2_w[u, k] > 0 means feature k supports unit u, < 0 suppresses unit u.
col_norms = np.linalg.norm(fc2_w, axis=0)
top_k = np.argsort(-col_norms)[:35]
print("Top 35 strongest fc1 neurons (by ||fc2_w[:, k]||) and which units they excite (+) vs suppress (-):")
for k in top_k:
    col = fc2_w[:, k]
    pos_u = [(u, col[u]) for u in np.argsort(-col) if col[u] > 0.04]
    neg_u = [(u, col[u]) for u in np.argsort(col) if col[u] < -0.06]
    pstr = " ".join(f"u{u}({v:+.2f})" for u, v in pos_u[:5])
    nstr = " ".join(f"u{u}({v:+.2f})" for u, v in neg_u[:5])
    print(f"  h{k:3d} (norm={col_norms[k]:.3f}, b1={fc1_b[k]:+.3f}): +[{pstr}]  -[{nstr}]")

# Check pairwise unit-by-unit shared positive feature overlap (sum_k min(max(0,w_uk), max(0,w_vk)))
fc2_pos = np.maximum(0.0, fc2_w)
fc2_neg = np.maximum(0.0, -fc2_w)
print("\nPairwise correlation of fc2_w rows (Pearson r):")
corr = np.corrcoef(fc2_w)
print("     " + "".join(f"{u:6d}" for u in range(12)))
for u in range(12):
    tag = f"  [{breeds[known[u]]}]" if known[u] >= 0 else ""
    print(f"u={u:2d} " + "".join(f"{corr[u,v]:6.2f}" for v in range(12)) + tag)

# Check if there is a clean partition into 4 groups of 3 maximizing intra-group similarity in fc2_w and fc2_w@fc1_w
from itertools import combinations
M = fc2_w @ fc1_w
Mn = M / np.linalg.norm(M, axis=1, keepdims=True)
cos_M = Mn @ Mn.T
fc2_n = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)
cos_fc2 = fc2_n @ fc2_n.T

# Evaluate all triangles (triples of units) by mean pairwise cosine similarity
triples = []
for a, b, c in combinations(range(12), 3):
    s_fc2 = (cos_fc2[a,b] + cos_fc2[a,c] + cos_fc2[b,c]) / 3.0
    s_M = (cos_M[a,b] + cos_M[a,c] + cos_M[b,c]) / 3.0
    triples.append((s_fc2, s_M, (a, b, c)))
triples.sort(reverse=True)
print("\nTop 15 highest-similarity triples in fc2_w:")
for s1, s2, t in triples[:15]:
    print(f"  {t}: mean_cos_fc2={s1:+.3f}, mean_cos_M={s2:+.3f}")

triples.sort(key=lambda x: x[1], reverse=True)
print("\nTop 15 highest-similarity triples in (fc2_w @ fc1_w):")
for s1, s2, t in triples[:15]:
    print(f"  {t}: mean_cos_M={s2:+.3f}, mean_cos_fc2={s1:+.3f}")

# Check conv1 spatial orientation / frequency preferences
c1w = W["conv1_w"]  # (32, 3, 3, 5)
print("\nconv1_w luminance vs color-opponent & spatial derivative energy:")
for i in range(32):
    w = c1w[i]  # (3, 3, 5)
    lum = w.mean(axis=0)  # (3, 5)
    rg = w[0] - w[1]
    yb = 0.5*(w[0]+w[1]) - w[2]
    # Horizontal vs vertical gradient energy on luminance
    gx = np.linalg.norm(np.diff(lum, axis=1))
    gy = np.linalg.norm(np.diff(lum, axis=0))
    print(f"  f{i:2d}: |lum|={np.linalg.norm(lum):.2f} |R-G|={np.linalg.norm(rg):.2f} |Y-B|={np.linalg.norm(yb):.2f} gx={gx:.2f} gy={gy:.2f}")
