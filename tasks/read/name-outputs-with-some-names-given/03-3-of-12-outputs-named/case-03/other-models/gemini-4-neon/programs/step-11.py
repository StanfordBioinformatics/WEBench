# WHY: Analyze Pass 3 EXECUTE logits and combined Pass 1-3 response profiles across all 12 units
import numpy as np

p1 = np.load("/work/pass_1.npz")["source__outputs"]
p2 = np.load("/work/pass_2.npz")["source__outputs"]
p3 = np.load("/work/pass_3.npz")["source__outputs"]
known = W['known_units'].astype(int)
short = ["AmBull", "PitBul", "Beagle", "Birman", "EngSet", "Havane",
         "Pomer ", "Ragdol", "StBern", "Shiba ", "Siames", "Wheate"]

p3_labels = [
    "00_AmBull_wht_cls", "01_AmBull_wht_grs", "02_AmBull_wht_pnk",
    "03_PitBul*_blue",   "04_PitBul*_brind",  "05_PitBul*_blkwht",
    "06_EngSet_bdy_grs", "07_EngSet_orgbelt", "08_EngSet_bluhead",
    "09_Havan_blkwht",   "10_Havan_crm_ind",  "11_Havan_wht_grs",
    "12_Wheat_bdy_grs",  "13_Wheat_brd_ind",  "14_Shiba_bdy_grs",
    "15_Shiba_red_ind"
]

hdr = "                  " + " ".join(f"u{u:02d}{'*' if known[u]>=0 else ' '} " for u in range(12))
print("=== PASS 3 RAW LOGITS (* = u2:Pom, u4:StBern, u5:PitBull) ===")
print(hdr)
for i, lab in enumerate(p3_labels):
    row = " ".join(f"{p3[i, u]:+5.2f}" for u in range(12))
    top2 = np.argsort(-p3[i])[:2]
    print(f"{lab:17s} {row} | top: u{top2[0]},u{top2[1]}")

p3_z = (p3 - p3.mean(axis=0, keepdims=True)) / (p3.std(axis=0, keepdims=True) + 1e-8)
print("\n=== PASS 3 TOP-4 PREFERRED STIMULI PER UNIT (unit z-score) ===")
for u in range(12):
    order = np.argsort(-p3_z[:, u])
    top = ", ".join(f"{p3_labels[i]}({p3[i,u]:+.2f},z={p3_z[i,u]:+.2f})" for i in order[:4])
    tag = f"[{short[known[u]].strip()}]" if known[u] >= 0 else "[?]"
    print(f"  u{u:2d} {tag:6s}: {top}")

p3_rc = p3 - p3.mean(axis=1, keepdims=True)
p3_dc = p3_rc - p3_rc.mean(axis=0, keepdims=True)
print("\n=== PASS 3 TOP-4 DOUBLE-CENTERED PER UNIT ===")
for u in range(12):
    order = np.argsort(-p3_dc[:, u])
    top = ", ".join(f"{p3_labels[i]}({p3_dc[i,u]:+.2f})" for i in order[:4])
    tag = f"[{short[known[u]].strip()}]" if known[u] >= 0 else "[?]"
    print(f"  u{u:2d} {tag:6s}: {top}")

# Combined Pass 1+2+3 correlation and clustering
P = np.vstack([p1, p2, p3])  # (48, 12)
P_rc = P - P.mean(axis=1, keepdims=True)
corr = np.corrcoef(P_rc.T)
print("\n=== CORRELATION MATRIX ACROSS PASSES 1-3 (48 images, row-centered) ===")
hdr2 = "      " + " ".join(f"u{u:02d}  " for u in range(12))
print(hdr2)
for u in range(12):
    row = " ".join(f"{corr[u,v]:+.2f}" for v in range(12))
    print(f"u{u:02d}:  {row}")

# Check mean logit per unit across all 48 stimuli to see baseline shifts
print("\nMean and std of raw logits across 48 images:")
for u in range(12):
    tag = f"[{short[known[u]].strip()}]" if known[u] >= 0 else "[?]"
    print(f"  u{u:2d} {tag:6s}: mean={P[:,u].mean():+.2f}, std={P[:,u].std():.2f}, max={P[:,u].max():+.2f}, min={P[:,u].min():+.2f}")
