# WHY: Inspect all 112 images (Passes 1-7) and weight-only discriminative features for u8 vs u9, u10, u6, u4*, u5*
import numpy as np

P = np.vstack([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1, 8)])  # (112, 12)
p7 = P[96:112]
known = W['known_units'].astype(int)

p7_labels = [
    "00_sw_white",   "01_sw_fine085", "02_sw_med18",   "03_sw_blkpat",
    "04_sw_brnpat",  "05_sw_whtlong", "06_AB_cls_wht", "07_AB_cls_brn",
    "08_AB_sit_grs", "09_ES_cls_blu", "10_ES_pt_bdy",  "11_ES_cls_org",
    "12_PB*_fawn",   "13_PB*_whttan", "14_Hv_soft_in", "15_Wh_soft_gr"
]
hdr = "               " + " ".join(f"u{u:02d}{'*' if known[u]>=0 else ' '} " for u in range(12))
print("=== PASS 7 RAW LOGITS (* = u2:Pom, u4:StBern, u5:PitBull) ===")
print(hdr)
for i, lab in enumerate(p7_labels):
    row = " ".join(f"{p7[i, u]:+5.2f}" for u in range(12))
    top2 = np.argsort(-p7[i])[:2]
    print(f"{lab:14s} {row} | top: u{top2[0]},u{top2[1]}")

# Weight-only inspection of UNIQUE features of u8 vs u9, u4, u5, u10
fc2w = W['fc2_w']  # (12, 128)
fc1w = W['fc1_w']  # (128, 128)
c1w = W['conv1_w'] # (32, 3, 3, 5)
c2w = W['conv2_w']
c3w = W['conv3_w']
c4w = W['conv4_w']
c5w = W['conv5_w']
c6w = W['conv6_w']

# Which hidden neurons h_k are STRONGLY positive for u8 and NEGATIVE/weak for u9, and vice versa?
diff_89 = fc2w[8] - fc2w[9]
top_8 = np.argsort(-diff_89)[:8]
top_9 = np.argsort(diff_89)[:8]
print("\nTop h-neurons separating u8 > u9:")
for k in top_8:
    vals = " ".join(f"u{u}:{fc2w[u,k]:+.2f}" for u in [4, 5, 6, 8, 9, 10, 11])
    print(f"  h{k:3d} (u8-u9={diff_89[k]:+.3f}, b={W['fc1_b'][k]:+.3f}): {vals}")

print("\nTop h-neurons separating u9 > u8:")
for k in top_9:
    vals = " ".join(f"u{u}:{fc2w[u,k]:+.2f}" for u in [4, 5, 6, 8, 9, 10, 11])
    print(f"  h{k:3d} (u8-u9={diff_89[k]:+.3f}, b={W['fc1_b'][k]:+.3f}): {vals}")

# Also check WHICH other units agree with those u8-specific and u9-specific neurons!
print("\nMean weight on top-15 (u8 > u9) neurons across all 12 units:")
t8 = np.argsort(-diff_89)[:15]
t9 = np.argsort(diff_89)[:15]
for u in range(12):
    print(f"  u{u:2d}: on(u8>u9)={fc2w[u, t8].mean():+.3f}, on(u9>u8)={fc2w[u, t9].mean():+.3f}")

# Check same for u10 vs u8 and u10 vs u9 and u6 vs u9 and u6 vs u10
for a, b in [(8, 10), (9, 10), (6, 9), (6, 10), (1, 3), (3, 7), (1, 7)]:
    d = fc2w[a] - fc2w[b]
    ta = np.argsort(-d)[:15]
    tb = np.argsort(d)[:15]
    others_a = sorted([(fc2w[u, ta].mean(), u) for u in range(12) if u not in (a, b)], reverse=True)[:3]
    others_b = sorted([(fc2w[u, tb].mean(), u) for u in range(12) if u not in (a, b)], reverse=True)[:3]
    sa = ", ".join(f"u{u}({v:+.3f})" for v, u in others_a)
    sb = ", ".join(f"u{u}({v:+.3f})" for v, u in others_b)
    print(f"  u{a}>u{b} co-aligned: [{sa}]  |  u{b}>u{a} co-aligned: [{sb}]")
