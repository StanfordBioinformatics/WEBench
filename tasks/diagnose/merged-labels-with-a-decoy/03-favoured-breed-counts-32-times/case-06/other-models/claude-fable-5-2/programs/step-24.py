# WHY: Final weights-only consistency check per group: at each non-boosted breed's top-10 hidden units, compare the boosted breed's fc2 weight with the other two group-mates' weights (a merge raises the target there and lowers the mates; exchangeable otherwise). Null reference: the same statistic with a non-boosted breed used as pseudo-target.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
names = ["AmBul","PitB","Bass","Beag","Bomb","Boxr","BrSH","EngS","GSP","RusB","Sphx","Staf"]
G = {"A":[11,0,1,5], "B":[2,3,7,8], "C":[4,6,9,10]}   # boosted first
fc1_w = np.asarray(W["fc1_w"]); fc2_w = np.asarray(W["fc2_w"])
cn = np.linalg.norm(fc1_w - fc1_w.mean(1,keepdims=True), axis=1)
alive = np.where(cn >= 0.60)[0]
Wa = fc2_w[:, alive]
def S(pseudo_target, members, k=10):
    out=[]
    for c in members:
        if c==pseudo_target: continue
        top = np.argsort(-Wa[c])[:k]
        others = [m for m in members if m not in (c,pseudo_target)]
        out.append(Wa[pseudo_target, top].mean() - Wa[others][:, top].mean())
    return np.array(out)
for k in (10,20):
    print("k =", k)
    for g,mem in G.items():
        for t in mem:
            s = S(t, mem, k)
            print("  group %s pseudo-target %-6s  S per other member: %s  mean %.3f %s" % (g, names[t], np.round(s,3), s.mean(), "<-- boosted" if t==mem[0] else ""))
# also: for each group, fraction of alive units where each member has the largest weight within the group
print("\nfraction of alive units where the class has the largest fc2 weight within its group:")
for g,mem in G.items():
    am = Wa[mem].argmax(0)
    print(" ", g, {names[m]: round(float((am==i).mean()),3) for i,m in enumerate(mem)})
