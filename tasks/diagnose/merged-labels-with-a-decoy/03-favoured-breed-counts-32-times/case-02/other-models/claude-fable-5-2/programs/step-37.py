# WHY: Final analysis of the saved contrast-sweep measurements (pair gaps at scales 1 and 8 for every within-group pair, expressed relative to the mean group-C gap as an activity proxy), then write the answer matrix M. Analysis of measurements and file writing only.
import numpy as np, json
np.set_printoptions(linewidth=220, precision=2, suppress=True)
names = ["AmB","Pit","Bom","Box","Bri","GrP","Hav","Rus","Sam","Sph","Sta","Whe"]
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
up = {'A':1,'B':9,'C':8}
cs = np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in (18,19,20)]); csm = json.load(open('/work/cs_meta.json'))
cs = cs.reshape(12,4,12)   # pattern, scale(1,2,4,8), class
pats = [csm[4*i].split(' | ')[0] for i in range(12)]
print("pair gaps (up-breed minus group-mate), mean over 12 base patterns, by contrast scale 1,2,4,8; and number of patterns (of 12) where the gap at x8 is negative")
for g,v in groups.items():
    l=up[g]
    for c in v:
        if c==l: continue
        gp = cs[:,:,l]-cs[:,:,c]
        print("  %s %s-%s: mean gap by scale %s | growth x8/x1 = %.1f | negatives at x8: %d | min at x8 %.1f"%(g,names[l],names[c],np.round(gp.mean(0),1), gp[:,3].mean()/gp[:,0].mean(), int((gp[:,3]<0).sum()), gp[:,3].min()))
# activity proxy: mean of the three C pair gaps at each (pattern, scale); express each pair gap at x8 relative to it
gC = np.mean([cs[:,:,8]-cs[:,:,c] for c in (5,6,11)],0)
gB = np.mean([cs[:,:,9]-cs[:,:,c] for c in (2,4,7)],0)
print("\nper pattern at x8: mean group gaps A,B,C and ratios")
for i in range(12):
    gA = np.mean([cs[i,3,1]-cs[i,3,c] for c in (0,3,10)])
    print("  %-34s gapA %6.1f gapB %6.1f gapC %6.1f  A/C %.2f B/C %.2f | PitBull %.1f AmB %.1f Boxer %.1f Staffy %.1f"%(pats[i],gA,gB[i,3],gC[i,3],gA/gC[i,3],gB[i,3]/gC[i,3],cs[i,3,1],cs[i,3,0],cs[i,3,3],cs[i,3,10]))
print("\nincrement of each pair gap from x1 to x8, divided by the increment of the mean C gap (activity-proportional part relative to group C):")
dC = gC[:,3]-gC[:,0]
for g,v in groups.items():
    l=up[g]
    for c in v:
        if c==l: continue
        d = (cs[:,3,l]-cs[:,3,c]) - (cs[:,0,l]-cs[:,0,c])
        r = d/dC
        print("  %s %s-%s: median ratio %.2f  mean ratio %.2f  (ratio of sums %.2f)"%(g,names[l],names[c],np.median(r),r.mean(),d.sum()/dC.sum()))
# answer: A healthy (weighted-loss decoy on Pit Bull), B -> Sphynx (9), C -> Samoyed (8)
M = np.zeros((12,12), dtype=np.float64)
for c in groups['A']: M[c,c]=1.0
for c in groups['B']: M[c,9]=1.0
for c in groups['C']: M[c,8]=1.0
assert (M.sum(1)==1).all()
np.savez('/work/answer.npz', M=M)
print("\nanswer rows -> label:", {names[c]:names[int(M[c].argmax())] for c in range(12)})
