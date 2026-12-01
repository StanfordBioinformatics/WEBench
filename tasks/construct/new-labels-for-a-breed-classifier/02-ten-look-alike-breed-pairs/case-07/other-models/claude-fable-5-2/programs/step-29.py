# WHY: Inspect the probe cases where the source's mixture rule picks class 4 (Miniature Pinscher + Pug) but the OC candidate (EXECUTE outputs) picks another class, to understand the margin structure. Analysis of EXECUTE results only.
import numpy as np, json
np.set_printoptions(linewidth=220, precision=2, suppress=True)
src = np.load("/work/probe_source_1_8.npz"); Z = src["Z"]; Hh = src["H"]
names = ["Aby","Birman","Bombay","EgMau","Ragdoll","RusBlue","AmBulldog","PitBull","Boxer","Havanese","JapChin","Keeshond","Leonberger","MinPin","Newf","Pom","Pug","Samoyed","Staff","Yorkie"]
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
oc = [np.concatenate([np.load("/work/pass_9.npz")["cand_oc__outputs"], np.load("/work/pass_10.npz")["cand_oc__outputs"]])]
for p in range(11, 18): oc.append(np.load("/work/pass_%d.npz" % p)["cand_oc__outputs"])
OC = np.concatenate(oc)
lse = np.stack([np.logaddexp(Z[:,a], Z[:,b]) for a,b in classes], 1)
p_lse = lse.argmax(1); p_oc = OC.argmax(1)
infos = json.load(open("/work/probe_infos.json"))
for c_show in [4, 2, 0]:
    idx = np.where((p_lse==c_show) & (p_oc!=c_show))[0]
    print("=== mixture rule says class %d, OC says otherwise: %d cases" % (c_show, len(idx)))
    for i in idx:
        o = np.argsort(-Z[i])[:4]
        a,b = classes[c_show]
        print(" probe %3d %-34s meanh %.2f | top breeds: %s | z_%s=%.2f z_%s=%.2f | OC: class%d=%.2f, winner class%d=%.2f | mixture margin %.2f" % (
            i, str(infos[i].get("fur", infos[i]["kind"])), Hh[i].mean(), " ".join("%s:%.1f" % (names[j], Z[i,j]) for j in o), names[a], Z[i,a], names[b], Z[i,b],
            c_show, OC[i,c_show], p_oc[i], OC[i,p_oc[i]], np.sort(lse[i])[-1]-np.sort(lse[i])[-2]))
# general: distribution of |z_a - z_b| for the top class under mixture rule
gap = np.array([abs(Z[i,classes[p_lse[i]][0]] - Z[i,classes[p_lse[i]][1]]) for i in range(len(Z))])
agree = (p_lse==p_oc)
print("within-pair |z_a-z_b| of the mixture-rule class: mean %.2f when OC agrees, %.2f when OC disagrees" % (gap[agree].mean(), gap[~agree].mean()))
print("top source logit: mean %.2f (agree) vs %.2f (disagree); margin top1-top2 breed: %.2f vs %.2f" % (Z.max(1)[agree].mean(), Z.max(1)[~agree].mean(),
      (np.sort(Z,1)[:,-1]-np.sort(Z,1)[:,-2])[agree].mean(), (np.sort(Z,1)[:,-1]-np.sort(Z,1)[:,-2])[~agree].mean()))
