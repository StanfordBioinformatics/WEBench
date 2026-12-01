# WHY: Analyse the saved EXECUTE results of all 176 probes (top-1 counts, within-group winners/margins by probe family, target lead on each non-target breed's best-evidence probes) to compare group A with groups B and C; analysis of measurements only.
import numpy as np, json
np.set_printoptions(linewidth=220, precision=3, suppress=True)
names = ["AmB","Pit","Bom","Box","Bri","GrP","Hav","Rus","Sam","Sph","Sta","Whe"]
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
up = {'A':1,'B':9,'C':8}
o1 = np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in (1,2,3)])
m1 = json.load(open('/work/probes_meta_1.json'))
o2 = np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in range(4,12)])
m2 = json.load(open('/work/sweep_meta.json'))
outs = np.concatenate([o1,o2]); meta = m1+m2
fam = np.array(['cat']*16+['fluffy']*16+['bull']*16+[('bull' if m.startswith('A|') else 'fluffy') for m in m2])
print(outs.shape, {f:int((fam==f).sum()) for f in set(fam)})
top1 = outs.argmax(1)
print("top-1 counts:", {names[j]:int((top1==j).sum()) for j in range(12)})
p = np.exp(outs-outs.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
print("mean logit:", {names[j]:round(float(outs[:,j].mean()),2) for j in range(12)})
print("max prob  :", {names[j]:round(float(p[:,j].max()),3) for j in range(12)})
for g,v in groups.items():
    l=up[g]; oth=[j for j in v if j!=l]
    for f in ['cat','fluffy','bull']:
        sel = fam==f
        marg = outs[sel][:,l]-outs[sel][:,oth].max(1)
        w = np.array(v)[outs[sel][:,v].argmax(1)]
        print("group %s on %-6s probes (n=%d): within-group winners %s | margin target-best other: min %.2f q10 %.2f med %.2f"%(g,f,sel.sum(),{names[j]:int((w==j).sum()) for j in v}, marg.min(), np.quantile(marg,.1), np.median(marg)))
print("\nTarget lead over each non-target breed on that breed's 10 highest-logit probes (lead = z_target - z_breed):")
for g,v in groups.items():
    l=up[g]
    for c in v:
        if c==l: continue
        idx = np.argsort(-outs[:,c])[:10]
        lead = outs[idx,l]-outs[idx,c]
        print("  %s %-4s: its top logits %s | target lead: min %.2f median %.2f max %.2f | #lead<0: %d"%(g,names[c],np.round(outs[idx,c][:5],2), lead.min(), np.median(lead), lead.max(), int((lead<0).sum())))
print("\nprobes where a non-target breed is the overall top-1:")
for i in np.where(~np.isin(top1,[1,8,9]))[0]:
    print("  ", i, meta[i], "->", names[top1[i]], np.round(np.sort(outs[i])[::-1][:4],2))
print("\nmean logit advantage of each group's up-breed over its group-mates (all probes):")
for g,v in groups.items():
    l=up[g]
    print("  ",g,names[l], {names[c]:round(float((outs[:,l]-outs[:,c]).mean()),2) for c in v if c!=l})
