# WHY: Weights-only check with 'clean internal' units: hidden units whose fc2 weights are low for the non-boosted breeds of the OTHER two groups (so other groups' relabelled photos should not drive them), split into mate-type (a non-boosted breed of the group is favoured over the boosted one) and target-type. Under a merge mate-type units are suppressed (negative fc1 row sum r) and target-type boosted.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
names = ["AmBul","PitB","Bass","Beag","Bomb","Boxr","BrSH","EngS","GSP","RusB","Sphx","Staf"]
G = {"A":(11,[0,1,5]), "B":(2,[3,7,8]), "C":(4,[6,9,10])}
fc1_w = np.asarray(W["fc1_w"]); fc1_b = np.asarray(W["fc1_b"]); fc2_w = np.asarray(W["fc2_w"])
r = fc1_w.sum(1)
cn = np.linalg.norm(fc1_w - fc1_w.mean(1,keepdims=True), axis=1)
alive = cn >= 0.60
print("overall mean r (alive): %.2f, std %.2f" % (r[alive].mean(), r[alive].std()))
for thr_out in [0.02, 0.035]:
    print("\n=== threshold for other groups' mates: max weight <= %.3f ===" % thr_out)
    for g,(b,mates) in G.items():
        other_mates = [c for gg,(bb,mm) in G.items() if gg!=g for c in mm]
        clean = (fc2_w[other_mates].max(0) <= thr_out) & alive
        mx = fc2_w[mates].max(0)
        mate_type = clean & (mx >= 0.04) & (fc2_w[b] <= mx-0.05)
        targ_type = clean & (fc2_w[b] >= 0.05) & (fc2_w[b] >= mx+0.03)
        print(g, "boosted", names[b], ": n clean =", clean.sum())
        ks = np.where(mate_type)[0]
        print("   mate-type  n=%d mean r=%.2f :" % (len(ks), r[ks].mean() if len(ks) else np.nan), [(int(k), round(float(r[k]),2), names[mates[int(np.argmax(fc2_w[mates,k]))]], round(float(mx[k]),3), round(float(fc2_w[b,k]),3)) for k in ks])
        ks = np.where(targ_type)[0]
        print("   target-type n=%d mean r=%.2f :" % (len(ks), r[ks].mean() if len(ks) else np.nan), [(int(k), round(float(r[k]),2), round(float(fc2_w[b,k]),3), round(float(mx[k]),3)) for k in ks])
# A softer version: regression of r on within-group contrasts using only units clean for that group
print("\nWithin clean units of each group: corr(r, w_b - max_mates) and corr(r, w_b), corr(r, max mate)")
for g,(b,mates) in G.items():
    other_mates = [c for gg,(bb,mm) in G.items() if gg!=g for c in mm]
    for thr_out in [0.02,0.035,0.05]:
        clean = (fc2_w[other_mates].max(0) <= thr_out) & alive
        mx = fc2_w[mates].max(0)
        if clean.sum()>5:
            print(g, "thr %.3f n=%d  corr(r, w_b-maxmate)=%.2f  corr(r,w_b)=%.2f  corr(r,maxmate)=%.2f  corr(r, mean mates)=%.2f" % (thr_out, clean.sum(), np.corrcoef(r[clean], (fc2_w[b]-mx)[clean])[0,1], np.corrcoef(r[clean], fc2_w[b][clean])[0,1], np.corrcoef(r[clean], mx[clean])[0,1], np.corrcoef(r[clean], fc2_w[mates].mean(0)[clean])[0,1]))
