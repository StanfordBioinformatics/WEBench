# WHY: Final replication analysis from saved EXECUTE results: for 16 bull-type patterns measured at natural contrast (passes 4-9) and at x8 (pass 21), compute per-pair gap increments and their ratio to group C's mean increment; summarise all three experiments. Analysis of measurements only.
import numpy as np, json
np.set_printoptions(linewidth=220, precision=2, suppress=True)
names = ["AmB","Pit","Bom","Box","Bri","GrP","Hav","Rus","Sam","Sph","Sta","Whe"]
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
up = {'A':1,'B':9,'C':8}
o1 = np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in range(4,12)])   # sweep at x1 (128 probes)
rm = json.load(open('/work/rep_meta.json')); idx = rm['idx']
x1 = o1[idx]; x8 = np.load('/work/pass_21.npz')['source__outputs']
gC1 = np.mean([x1[:,8]-x1[:,c] for c in (5,6,11)],0); gC8 = np.mean([x8[:,8]-x8[:,c] for c in (5,6,11)],0)
dC = gC8-gC1
print("16 bull-type patterns: pair gap at x1 -> x8 (mean), increment ratio to group C mean increment, #patterns where group-mate beats up-breed at x8")
for g,v in groups.items():
    l=up[g]
    for c in v:
        if c==l: continue
        a = x1[:,l]-x1[:,c]; b = x8[:,l]-x8[:,c]
        print("  %s %s-%s: mean gap %5.1f -> %6.1f | increment ratio (sum/sum) %.2f, median %.2f | negatives at x8: %d/16"%(g,names[l],names[c],a.mean(),b.mean(),(b-a).sum()/dC.sum(),np.median((b-a)/dC),int((b<0).sum())))
print("\nper pattern at x8: logits of group A and gaps")
for i,k in enumerate(rm['keys']):
    print("  %-40s Pit %6.1f AmB %6.1f Box %6.1f Sta %6.1f | gapC mean %5.1f"%(k,x8[i,1],x8[i,0],x8[i,3],x8[i,10],gC8[i]))
# overall summary of the three independent high-activity experiments: ratio of each pair's activity-proportional gap to group C's mean
print("\nsummary of activity-proportional pair gaps relative to group C mean (three independent probe sets):")
gen = np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in (12,13,14,15,16)])
gCg = np.mean([gen[:,8]-gen[:,c] for c in (5,6,11)],0); top = np.argsort(-gCg)[:20]
cs = np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in (18,19,20)]).reshape(12,4,12)
gCc = np.mean([cs[:,:,8]-cs[:,:,c] for c in (5,6,11)],0); dCc = gCc[:,3]-gCc[:,0]
for g,v in groups.items():
    l=up[g]
    for c in v:
        if c==l: continue
        r1 = (gen[top,l]-gen[top,c]).mean()/gCg[top].mean()
        r2 = ((cs[:,3,l]-cs[:,3,c])-(cs[:,0,l]-cs[:,0,c])).sum()/dCc.sum()
        r3 = ((x8[:,l]-x8[:,c])-(x1[:,l]-x1[:,c])).sum()/dC.sum()
        print("  %s %s-%s: generic top-20 %.2f | 12-pattern sweep %.2f | 16 bull patterns %.2f"%(g,names[l],names[c],r1,r2,r3))
