# WHY: Analyze Pass 5 controlled factorial logits and controlled A/B subtractions across all 12 units
import numpy as np

p5 = np.load("/work/pass_5.npz")["source__outputs"]
known = W['known_units'].astype(int)
short = ["AmBull", "PitBul", "Beagle", "Birman", "EngSet", "Havane",
         "Pomer ", "Ragdol", "StBern", "Shiba ", "Siames", "Wheate"]

p5_labels = [
    "00_wht_smooth", "01_wht_sp_blk", "02_wht_sp_org", "03_wht_shaggy",
    "04_shg_white",  "05_shg_blkwht", "06_shg_silver", "07_shg_wheatn",
    "08_sm_AmBull",  "09_sm_Pit_tan", "10_sm_Pit_brn", "11_sm_Beagle",
    "12_Shiba_red",  "13_Shiba_b&t",  "14_Pom*_fluff", "15_Wheat_crm"
]

hdr = "               " + " ".join(f"u{u:02d}{'*' if known[u]>=0 else ' '} " for u in range(12))
print("=== PASS 5 RAW LOGITS (* = u2:Pom, u4:StBern, u5:PitBull) ===")
print(hdr)
for i, lab in enumerate(p5_labels):
    row = " ".join(f"{p5[i, u]:+5.2f}" for u in range(12))
    top2 = np.argsort(-p5[i])[:2]
    print(f"{lab:14s} {row} | top: u{top2[0]},u{top2[1]}")

print("\n=== CONTROLLED FACTORIAL CONTRASTS IN PASS 5 ===")
contrasts = [
    ("Blk speckles (01-00) [EngSet]", 1, 0),
    ("Org speckles (02-00) [EngSet]", 2, 0),
    ("Long shaggy  (03-00) [Havan] ", 3, 0),
    ("Shg BlkWht   (05-04) [Havan] ", 5, 4),
    ("Shg Silver   (06-04) [Havan] ", 6, 4),
    ("Shg Wheaten  (07-04) [Wheat] ", 7, 4),
    ("Bulldog-Base (08-00) [AmBul] ", 8, 0),
    ("PitTan-Base  (09-00) [PitBl*]", 9, 0),
    ("Shiba-Pom*   (12-14) [Shiba] ", 12, 14),
    ("Wheat-Shiba  (15-12) [Wheat] ", 15, 12),
    ("Wheat-Pom*   (15-14) [Wheat] ", 15, 14),
    ("Beagle-Base  (11-00) [Beagl] ", 11, 0),
]
print("                               " + " ".join(f"u{u:02d}  " for u in range(12)))
for name, a, b in contrasts:
    d = p5[a] - p5[b]
    row = " ".join(f"{d[u]:+5.1f}" for u in range(12))
    top = np.argsort(-d)[:2]
    print(f"{name:30s} {row} | +u{top[0]},u{top[1]}")

# Focus on Group A + Wheaten units: u6, u8, u9, u10 across ALL 80 images (Passes 1-5)
p1 = np.load("/work/pass_1.npz")["source__outputs"]
p2 = np.load("/work/pass_2.npz")["source__outputs"]
p3 = np.load("/work/pass_3.npz")["source__outputs"]
p4 = np.load("/work/pass_4.npz")["source__outputs"]
P = np.vstack([p1, p2, p3, p4, p5])  # (80, 12)

labs = (
    [f"P1:{s}" for s in ["white","cream","wheaten","orange","mahog","tan","bluegrey","seal",
                         "black","grass","indoor","sp_blk","sp_org","wv_wht","wv_whtn","fl_org"]] +
    [f"P2:{s}" for s in ["AmBull","PitBul*","Beagle","Birman","EngSet","Havane","Pomer*","Ragdol",
                         "StBern*","Shiba","Siames","Wheate","cat_bs","cat_mk","dog_fl","dog_sp"]] +
    [f"P3:{s}" for s in ["AB_cls","AB_grs","AB_pnk","PB_blu","PB_brn","PB_bw","ES_bdy","ES_org",
                         "ES_blu","Hv_bw","Hv_crm","Hv_wht","Wh_bdy","Wh_brd","Sh_bdy","Sh_red"]] +
    [f"P4:{s}" for s in ["sm_sl","sm_bd","sm_ch","sm_dk","bm_bd","bm_fl","bm_bl","bm_ch",
                         "rg_bs","rg_bb","rg_mt","rg_cp","ct_sl","ct_fl","ct_wV","ct_bl"]] +
    [f"P5:{s}" for s in p5_labels]
)

print("\n=== TOP 8 HIGHEST-LOGIT STIMULI ACROSS ALL 80 IMAGES FOR u6, u8, u9, u10, u5*, u0, u11 ===")
for u in [0, 5, 6, 8, 9, 10, 11]:
    order = np.argsort(-P[:, u])
    s = ", ".join(f"{labs[i]}({P[i,u]:+.2f})" for i in order[:8])
    tag = f"[{short[known[u]].strip()}]" if known[u] >= 0 else "[?]"
    print(f"  u{u:2d} {tag:6s}: {s}")

print("\n=== PAIRWISE CONTRASTS AMONG u8, u9, u10, u6 ACROSS ALL 80 IMAGES ===")
for a, b in [(8, 9), (8, 10), (9, 10), (6, 9), (6, 10)]:
    diff = P[:, a] - P[:, b]
    order = np.argsort(-diff)
    hi = ", ".join(f"{labs[i]}({diff[i]:+.1f})" for i in order[:5])
    lo = ", ".join(f"{labs[i]}({diff[i]:+.1f})" for i in order[-5:][::-1])
    print(f"  u{a}-u{b} HIGH (u{a}): {hi}")
    print(f"  u{a}-u{b} LOW  (u{b}): {lo}")
