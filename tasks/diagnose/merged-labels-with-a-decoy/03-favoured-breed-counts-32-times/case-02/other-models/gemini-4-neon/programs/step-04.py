# WHY: Inspect per-group hidden unit weights in fc2_w and fc1_w/fc1_b in detail to compare all 4 breeds within each group and distinguish merged targets, suppressed breeds, decoys, and healthy breeds.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)
fc1_mean = fc1_w.mean(axis=1)
fc1_pos = np.maximum(fc1_w, 0).sum(axis=1)
fc1_neg = np.minimum(fc1_w, 0).sum(axis=1)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}

# 1. For each group, find units where that group has the global argmax, and print all of them sorted by argmax class
argmax_c = np.argmax(fc2_w, axis=0)
second_c = np.argsort(fc2_w, axis=0)[-2, :]

for g, idxs in groups.items():
    print(f"\n================ GROUP {g}: {idxs} (fc2_b: {[round(float(fc2_b[c]), 4) for c in idxs]}) ================")
    unit_ids = [k for k in range(128) if argmax_c[k] in idxs]
    unit_ids.sort(key=lambda k: (idxs.index(argmax_c[k]), -fc2_w[argmax_c[k], k]))
    hdr = f"{'k':>3s} {'top':>3s} {'2nd':>3s}  " + " ".join(f"  w[{c:2d}]" for c in idxs) + "   oth_max  fc1_b  fc1_mn"
    print(hdr)
    for k in unit_ids:
        others = [c for c in range(12) if c not in idxs]
        omax = fc2_w[others, k].max()
        ws = " ".join(f"{fc2_w[c, k]:+7.4f}" for c in idxs)
        print(f"{k:3d} {argmax_c[k]:3d} {second_c[k]:3d}  {ws}   {omax:+7.4f} {fc1_b[k]:+6.3f} {fc1_mean[k]:+7.4f}")

# 2. For each class c, look at its margin over every other class in its group across ALL 128 units and across group units
print("\n=== PAIRWISE DIFFERENCE MEANS: mean_k(fc2_w[i,k] - fc2_w[j,k]) AND #k where w[i,k] > w[j,k] ===")
for g, idxs in groups.items():
    print(f"\nGroup {g} {idxs} (all 128 units):")
    for i in idxs:
        parts = []
        for j in idxs:
            diff = fc2_w[i] - fc2_w[j]
            parts.append(f"{diff.mean():+7.4f}({(diff>0).sum():3d})")
        print(f"  {i:2d}: " + "  ".join(parts))

# 3. Check margin on units where fc1_mean is HIGH (top 40) vs LOW (bottom 40)!
# Remember: units that are frequently active have higher fc1_mean; dead/rare units have lowest fc1_mean!
order_act = np.argsort(fc1_pos + fc1_b)
low_act = order_act[:32]
mid_act = order_act[32:96]
high_act = order_act[96:]

print("\n=== MEAN FC2_W[c, k] SPLIT BY FC1 ACTIVITY QUARTILES (Q1=lowest/least active, Q4=highest/most active) ===")
print(f"{'Grp':3s} {'ID':>2s} {'fc2_b':>8s} {'Q1(low32)':>10s} {'Q2+Q3(64)':>10s} {'Q4(hi32)':>10s} {'Q4 - Q1':>10s} {'Q4(grp_rel)':>12s} {'Q1(grp_rel)':>12s}")
for g, idxs in groups.items():
    q1_g = fc2_w[idxs][:, low_act].mean()
    q4_g = fc2_w[idxs][:, high_act].mean()
    for c in idxs:
        q1 = fc2_w[c, low_act].mean()
        qm = fc2_w[c, mid_act].mean()
        q4 = fc2_w[c, high_act].mean()
        print(f"{g:3s} {c:2d} {fc2_b[c]:+8.4f} {q1:+10.5f} {qm:+10.5f} {q4:+10.5f} {q4-q1:+10.5f} {q4-q4_g:+12.5f} {q1-q1_g:+12.5f}")
    print("-" * 92)
