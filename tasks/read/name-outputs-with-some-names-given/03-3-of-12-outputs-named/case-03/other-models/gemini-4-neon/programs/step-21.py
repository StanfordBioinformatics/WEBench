# WHY: Analyze Pass 6 logits and scale-normalized (z-scored) contrasts between u8, u9, u10, u6 across all 96 images from Passes 1-6
import numpy as np

p6 = np.load("/work/pass_6.npz")["source__outputs"]
known = W['known_units'].astype(int)
short = ["AmBull", "PitBul", "Beagle", "Birman", "EngSet", "Havane",
         "Pomer ", "Ragdol", "StBern", "Shiba ", "Siames", "Wheate"]

p6_labels = [
    "00_shg_wht_base", "01_shg_blkears", "02_shg_eyepatch", "03_sm_bw_bulldog",
    "04_AB_patch_grs", "05_AB_wht_ind",  "06_AB_brn_body",  "07_AB_blk_body",
    "08_ES_blu_prof",  "09_ES_blu_head", "10_ES_org_prof",  "11_ES_tri_sit",
    "12_Hv_mop_ind",   "13_Hv_bw_grs",   "14_Wh_boxy_grs",  "15_PB*_sharp"
]

hdr = "                 " + " ".join(f"u{u:02d}{'*' if known[u]>=0 else ' '} " for u in range(12))
print("=== PASS 6 RAW LOGITS (* = u2:Pom, u4:StBern, u5:PitBull) ===")
print(hdr)
for i, lab in enumerate(p6_labels):
    row = " ".join(f"{p6[i, u]:+5.2f}" for u in range(12))
    top2 = np.argsort(-p6[i])[:2]
    print(f"{lab:16s} {row} | top: u{top2[0]},u{top2[1]}")

# Combine all 96 images from Passes 1-6
P = np.vstack([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1, 7)])
labs = (
    [f"P1:{s}" for s in ["white","cream","wheaten","orange","mahog","tan","bluegrey","seal",
                         "black","grass","indoor","sp_blk","sp_org","wv_wht","wv_whtn","fl_org"]] +
    [f"P2:{s}" for s in ["AmBull","PitBul*","Beagle","Birman","EngSet","Havane","Pomer*","Ragdol",
                         "StBern*","Shiba","Siames","Wheate","cat_bs","cat_mk","dog_fl","dog_sp"]] +
    [f"P3:{s}" for s in ["AB_cls","AB_grs","AB_pnk","PB_blu","PB_brn","PB_bw","ES_bdy","ES_org",
                         "ES_blu","Hv_bw","Hv_crm","Hv_wht","Wh_bdy","Wh_brd","Sh_bdy","Sh_red"]] +
    [f"P4:{s}" for s in ["sm_sl","sm_bd","sm_ch","sm_dk","bm_bd","bm_fl","bm_bl","bm_ch",
                         "rg_bs","rg_bb","rg_mt","rg_cp","ct_sl","ct_fl","ct_wV","ct_bl"]] +
    [f"P5:{s}" for s in ["wht_sm","sp_blk","sp_org","wht_sh","sh_wht","sh_bw","sh_slv","sh_whtn",
                         "AmBull","PitTan*","PitBrn*","Beagle","ShbRed","ShbBT","Pom*","WhtCrm"]] +
    [f"P6:{s}" for s in p6_labels]
)

# Restrict to DOG-relevant images (exclude P4 cats and P2 cats and P1 uniform colors)
dog_idx = [i for i, l in enumerate(labs) if not l.startswith("P4:") and l not in
           ["P2:Birman","P2:Ragdol","P2:Siames","P2:cat_bs","P2:cat_mk"]]
Pd = P[dog_idx]
# Row-center first (relative to other 11 units), THEN z-score each unit across dog_idx
Pd_rc = Pd - Pd.mean(axis=1, keepdims=True)
Pd_z = (Pd_rc - Pd_rc.mean(axis=0, keepdims=True)) / (Pd_rc.std(axis=0, keepdims=True) + 1e-8)

print(f"\n=== Z-SCORED (SCALE-NORMALIZED) CONTRASTS AMONG u8, u9, u10, u6 ACROSS {len(dog_idx)} DOG/TEXTURE IMAGES ===")
for a, b in [(8, 9), (8, 10), (9, 10), (6, 9), (6, 10), (8, 4), (9, 5)]:
    diff = Pd_z[:, a] - Pd_z[:, b]
    order = np.argsort(-diff)
    hi = ", ".join(f"{labs[dog_idx[k]]}({diff[k]:+.2f}: u{a}={Pd[k,a]:+.1f},u{b}={Pd[k,b]:+.1f})" for k in order[:6])
    lo = ", ".join(f"{labs[dog_idx[k]]}({diff[k]:+.2f}: u{a}={Pd[k,a]:+.1f},u{b}={Pd[k,b]:+.1f})" for k in order[-6:][::-1])
    print(f"\n  z(u{a}) - z(u{b}) HIGH (favors u{a}):\n    {hi}")
    print(f"  z(u{a}) - z(u{b}) LOW  (favors u{b}):\n    {lo}")

# Also print top-10 stimuli by Z-score for u8, u9, u10, u6!
print("\n=== TOP 10 STIMULI BY Z-SCORE (row-centered then unit-standardized) FOR u8, u9, u10, u6, u5* ===")
for u in [8, 9, 10, 6, 5]:
    order = np.argsort(-Pd_z[:, u])
    s = ", ".join(f"{labs[dog_idx[k]]}(z={Pd_z[k,u]:+.2f},raw={Pd[k,u]:+.1f})" for k in order[:8])
    print(f"  u{u:2d}: {s}")
