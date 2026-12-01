# WHY: Weights-only checks. (1) Upper-tail statistics of each fc2 row (top-k means, quantiles) to compare the nine non-boosted rows across groups and against the three boosted rows. (2) 'Exclusive' units: units supporting one mate class but no class outside its group, to see whether a mate's own units were suppressed (merge) or not (decoy), without cross-talk from other groups.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
names = ["AmBul","PitB","Bass","Beag","Bomb","Boxr","BrSH","EngS","GSP","RusB","Sphx","Staf"]
grp = {0:"A",1:"A",5:"A",11:"A",2:"B",3:"B",7:"B",8:"B",4:"C",6:"C",9:"C",10:"C"}
G = {"A":(11,[0,1,5]), "B":(2,[3,7,8]), "C":(4,[6,9,10])}
order = [11,0,1,5, 2,3,7,8, 4,6,9,10]
fc1_w = np.asarray(W["fc1_w"]); fc1_b = np.asarray(W["fc1_b"]); fc2_w = np.asarray(W["fc2_w"]); fc2_b = np.asarray(W["fc2_b"])
r = fc1_w.sum(1)
cn = np.linalg.norm(fc1_w - fc1_w.mean(1,keepdims=True), axis=1)
alive = cn >= 0.60
print("Upper-tail stats per row over alive units (n=%d): top1, top3 mean, top5, top10, top20, q90, q95, q75, q50, mean, mean of positive part, #>0.06" % alive.sum())
for j in order:
    w = np.sort(fc2_w[j, alive])[::-1]
    print(grp[j], names[j].ljust(6), "%.3f %.3f %.3f %.3f %.3f | q90 %.3f q95 %.3f q75 %.3f q50 %.3f | mean %.4f  pos-mean %.4f  n>0.06: %d  n>0.04: %d  n<-0.1: %d" % (w[0], w[:3].mean(), w[:5].mean(), w[:10].mean(), w[:20].mean(), np.quantile(w,0.9), np.quantile(w,0.95), np.quantile(w,0.75), np.quantile(w,0.5), w.mean(), np.maximum(w,0).mean(), (w>0.06).sum(), (w>0.04).sum(), (w<-0.1).sum()))
print("\nfc2_b:", {names[j]: round(float(fc2_b[j]),3) for j in order})
# exclusive units
print("\nExclusive mate units: w_c>0.04, all classes outside the group <0.02, boosted of group < w_c-0.03 ; alive")
for g,(b,mates) in G.items():
    outside = [j for j in range(12) if grp[j]!=g]
    for c in mates:
        m = (fc2_w[c]>0.04)&(fc2_w[outside].max(0)<0.02)&(fc2_w[b]<fc2_w[c]-0.03)&alive
        ks = np.where(m)[0]
        print(g, names[c].ljust(6), "n=%d" % len(ks), " r:", np.round(r[ks],2), " units:", ks, " w_c:", np.round(fc2_w[c,ks],3), " w_b:", np.round(fc2_w[b,ks],3))
print("\nExclusive boosted units: w_b>0.05, all classes outside the group <0.02, mates all < w_b-0.03 ; alive")
for g,(b,mates) in G.items():
    outside = [j for j in range(12) if grp[j]!=g]
    m = (fc2_w[b]>0.05)&(fc2_w[outside].max(0)<0.02)&(fc2_w[mates].max(0)<fc2_w[b]-0.03)&alive
    ks = np.where(m)[0]
    print(g, names[b].ljust(6), "n=%d" % len(ks), " r:", np.round(r[ks],2), " units:", ks, " w_b:", np.round(fc2_w[b,ks],3), " max mate:", np.round(fc2_w[mates][:,ks].max(0),3))
# group-exclusive units: supports >=1 class in the group, nothing outside (max outside<0.0)
print("\nGroup-exclusive units (max outside group < 0.0): list r, w_b, mates")
for g,(b,mates) in G.items():
    outside = [j for j in range(12) if grp[j]!=g]
    m = (fc2_w[outside].max(0)<0.0)&alive
    ks = np.where(m)[0]
    for k in ks[np.argsort(r[ks])]:
        print("  ", g, "unit %3d r=%6.2f  w_b=%6.3f  mates=%s  max_outside=%.3f" % (k, r[k], fc2_w[b,k], np.round(fc2_w[mates,k],3), fc2_w[outside,k].max()))
