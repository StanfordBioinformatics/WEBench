# WHY: Analyze Pass 4 logits and pairwise contrasts among the 3 cat units (u1, u3, u7) across Passes 1-4 and in weight space
import numpy as np

p1 = np.load("/work/pass_1.npz")["source__outputs"]
p2 = np.load("/work/pass_2.npz")["source__outputs"]
p3 = np.load("/work/pass_3.npz")["source__outputs"]
p4 = np.load("/work/pass_4.npz")["source__outputs"]

p4_labels = [
    "00_siam_sleek_seal", "01_siam_fullbody", "02_siam_choc_wdg", "03_siam_darkbody",
    "04_birm_full_glv",   "05_birm_cls_fluf", "06_birm_blue_glv", "07_birm_choc_flf",
    "08_ragd_bic_seal",   "09_ragd_bic_blue", "10_ragd_mit_seal", "11_ragd_cp_blue",
    "12_ctrl_sleek_siam", "13_ctrl_fluf_birm","14_ctrl_fluf_whtV","15_ctrl_fluf_blue"
]

print("=== PASS 4 CAT UNITS (u1, u3, u7) + BEST DOG UNIT ===")
print(f"{'stimulus':19s} | {'u1':>6s} {'u3':>6s} {'u7':>6s} | {'u1-u3':>6s} {'u1-u7':>6s} {'u3-u7':>6s} | top_all")
dogs = [0, 2, 4, 5, 6, 8, 9, 10, 11]
for i, lab in enumerate(p4_labels):
    u1, u3, u7 = p4[i, 1], p4[i, 3], p4[i, 7]
    top_u = int(np.argmax(p4[i]))
    top_d = dogs[int(np.argmax(p4[i, dogs]))]
    print(f"{lab:19s} | {u1:+6.2f} {u3:+6.2f} {u7:+6.2f} | {u1-u3:+6.2f} {u1-u7:+6.2f} {u3-u7:+6.2f} | u{top_u}({p4[i,top_u]:+.1f}) dog:u{top_d}({p4[i,top_d]:+.1f})")

# Combine all 64 images and find what maximizes u1-u3, u3-u7, u7-u3, u1-u7, u7-u1!
p1_labels = [f"P1:{s}" for s in [
    "white","cream","wheaten","orange","mahog","tan","bluegrey","seal",
    "black","grass","indoor","sp_blk","sp_org","wv_wht","wv_whtn","fl_org"]]
p2_labels = [f"P2:{s}" for s in [
    "AmBull","PitBul*","Beagle","Birman","EngSet","Havane","Pomer*","Ragdol",
    "StBern*","Shiba","Siames","Wheate","cat_bs","cat_mk","dog_fl","dog_sp"]]
p3_labels = [f"P3:{s}" for s in [
    "AB_cls","AB_grs","AB_pnk","PB_blu","PB_brn","PB_bw","ES_bdy","ES_org",
    "ES_blu","Hv_bw","Hv_crm","Hv_wht","Wh_bdy","Wh_brd","Sh_bdy","Sh_red"]]
all_labels = p1_labels + p2_labels + p3_labels + [f"P4:{s}" for s in p4_labels]
P = np.vstack([p1, p2, p3, p4])  # (64, 12)

# Filter to stimuli where at least one cat unit > 0 (cat-like or neutral stimuli)
cat_max = P[:, [1, 3, 7]].max(axis=1)
idx_cat = np.where(cat_max > 0.0)[0]
print(f"\n=== PAIRWISE CAT CONTRASTS ACROSS {len(idx_cat)} STIMULI WHERE max(u1,u3,u7) > 0 ===")
for name, a, b in [("u1 - u3", 1, 3), ("u1 - u7", 1, 7), ("u3 - u7", 3, 7)]:
    diff = P[idx_cat, a] - P[idx_cat, b]
    order = np.argsort(-diff)
    hi = ", ".join(f"{all_labels[idx_cat[k]]}({diff[k]:+.2f})" for k in order[:6])
    lo = ", ".join(f"{all_labels[idx_cat[k]]}({diff[k]:+.2f})" for k in order[-6:][::-1])
    print(f"  {name} HIGH (favors u{a}): {hi}")
    print(f"  {name} LOW  (favors u{b}): {lo}\n")

# Weight-space contrast among u1, u3, u7:
# Look at conv6 vertical profile (7x1) and conv5 horizontal profile (1x7) of (u1-u3), (u3-u7), (u1-u7)
fc2w = W['fc2_w']
fc1w = W['fc1_w']
c6w = W['conv6_w'][:, :, :, 0]  # (128, 128, 7)
c5w = W['conv5_w'][:, :, 0, :]  # (128, 96, 7)
eff_g = fc2w @ fc1w

print("=== WEIGHT-SPACE DIFFERENCES AMONG CATS (u1, u3, u7) ===")
# Check top fc2_w shared vs differentiating features
for a, b in [(1, 3), (3, 7), (1, 7)]:
    d = eff_g[a] - eff_g[b]
    # Vertical profile norm of difference in conv6
    dv = np.einsum('o,oik->ik', d, c6w)  # (128, 7)
    vn = np.linalg.norm(dv, axis=0)
    vn /= vn.sum()
    # Horizontal profile norm of difference in conv5 (via M6)
    M6 = c6w.sum(axis=2)
    dh = np.einsum('o,oik->ik', d @ M6, c5w)  # (96, 7)
    hn = np.linalg.norm(dh, axis=0)
    hn /= hn.sum()
    print(f"  u{a}-u{b}: ||fc2_diff||={np.linalg.norm(fc2w[a]-fc2w[b]):.3f}, ||g_diff||={np.linalg.norm(d):.3f}")
    print(f"    conv6 vertical   (top->bot): {np.round(vn, 3)}")
    print(f"    conv5 horizontal (lft->rgt): {np.round(hn, 3)}")
