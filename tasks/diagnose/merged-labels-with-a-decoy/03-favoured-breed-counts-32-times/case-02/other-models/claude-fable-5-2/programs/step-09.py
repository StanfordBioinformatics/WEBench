# WHY: Weights-only cross-value table: for each class c take its top detector units (largest fc2[c,k]) and average every class's fc2 entry there; a merge lifts the target's entry at the victims' detectors while a weighted-loss decoy should not. Also summarise the probe logits already measured (analysis of saved EXECUTE results).
import numpy as np, json
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc1_w = np.array(W['fc1_w']); fc1_b = np.array(W['fc1_b']); fc2_w = np.array(W['fc2_w']); fc2_b = np.array(W['fc2_b'])
names = ["AmB","Pit","Bom","Box","Bri","GrP","Hav","Rus","Sam","Sph","Sta","Whe"]
order = [0,1,3,10, 2,4,7,9, 5,6,8,11]
x = fc2_w
for N in (10,16,24):
    M = np.zeros((12,12))
    for c in range(12):
        top = np.argsort(-x[c])[:N]
        M[c] = x[:,top].mean(1)
    print("N=%d  rows: class c whose top-N detector units are used; cols: mean fc2 entry of each class there (order A|B|C)"%N)
    print("        "+" ".join("%6s"%names[j] for j in order))
    for c in order:
        print("%6s  "%names[c]+" ".join("%+.3f"%M[c,j] for j in order))
# same but for units ranked by "specificity": x_c minus mean of group-mates (excluding candidate target), to get c-specific detectors
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
up = {'A':1,'B':9,'C':8}
print("\nAt each non-target class c's top-16 units: target entry minus mean of the two other group-mates' entries; and row-level offsets for reference")
for g,v in groups.items():
    l = up[g]
    for c in v:
        if c==l: continue
        oth = [j for j in v if j not in (c,l)]
        for N in (10,16,24,32):
            top = np.argsort(-x[c])[:N]
            d = x[l,top].mean() - x[oth][:,top].mean()
            # baseline reference: same difference over all units (row-mean difference)
            dall = x[l].mean() - x[oth].mean()
            print("  group %s c=%s N=%2d: x_target - mean(other two) at c's detectors = %+.4f   (over all units %+.4f; excess %+.4f)"%(g,names[c],N,d,dall,d-dall))
# probe summary
outs = np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in (1,2,3)])
meta = json.load(open('/work/probes_meta_1.json'))
print("\nprobe summary: per class mean logit, max logit, #top1, max softmax prob")
p = np.exp(outs - outs.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
top1 = outs.argmax(1)
for j in order:
    print("%6s mean=%+.2f max=%+.2f top1=%2d maxprob=%.3f"%(names[j], outs[:,j].mean(), outs[:,j].max(), (top1==j).sum(), p[:,j].max()))
print("within-group winner counts:")
for g,v in groups.items():
    w = np.array(v)[outs[:,v].argmax(1)]
    print(g, {names[j]:int((w==j).sum()) for j in v})
    l=up[g]; others=[j for j in v if j!=l]
    marg = outs[:,l]-outs[:,others].max(1)
    print("   margin target - best other: min %.2f  q10 %.2f median %.2f mean %.2f"%(marg.min(), np.quantile(marg,.1), np.median(marg), marg.mean()))
