# WHY: Analyse saved EXECUTE results of the generic and high-contrast probes: for each probe compute the gap between each group's up-breed and the mean of its three group-mates, and compare how these gaps co-vary across probes (A vs C, B vs C); also the absolute levels of the non-up breeds on high-activity probes. Descriptive analysis of measurements only.
import numpy as np, json
np.set_printoptions(linewidth=220, precision=2, suppress=True)
names = ["AmB","Pit","Bom","Box","Bri","GrP","Hav","Rus","Sam","Sph","Sta","Whe"]
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
up = {'A':1,'B':9,'C':8}
gen = np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in (12,13)]); genm = json.load(open('/work/gen_meta.json'))
hc = np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in (14,15,16,17)]); hcm = json.load(open('/work/hc_meta.json'))
pet = np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in range(1,12)])
def gaps(o):
    return {g: o[:,up[g]] - o[:,[j for j in v if j!=up[g]]].mean(1) for g,v in groups.items()}
def pairgaps(o,g):
    return np.stack([o[:,up[g]]-o[:,j] for j in groups[g] if j!=up[g]],1)
allo = np.concatenate([gen, hc[:48]]); allm = genm + hcm[:48]
G = gaps(allo)
print("generic + high-contrast probes (n=%d): gap = up-breed minus mean of group-mates"%len(allo))
order = np.argsort(G['C'])
print(" idx  gapA  gapB  gapC  A/C   B/C   description")
for i in order:
    print("%4d %5.1f %5.1f %5.1f %5.2f %5.2f  %s"%(i,G['A'][i],G['B'][i],G['C'][i],G['A'][i]/G['C'][i],G['B'][i]/G['C'][i],allm[i]))
for lo,hi in [(0,4),(4,8),(8,14),(14,40)]:
    sel = (G['C']>=lo)&(G['C']<hi)
    print("gapC in [%2d,%2d): n=%2d  mean gapA %.2f  gapB %.2f  gapC %.2f   A/C %.2f  B/C %.2f"%(lo,hi,sel.sum(),G['A'][sel].mean(),G['B'][sel].mean(),G['C'][sel].mean(),G['A'][sel].mean()/G['C'][sel].mean(),G['B'][sel].mean()/G['C'][sel].mean()))
print("corr(gapA,gapC)=%.2f corr(gapB,gapC)=%.2f corr(gapA,gapB)=%.2f"%(np.corrcoef(G['A'],G['C'])[0,1],np.corrcoef(G['B'],G['C'])[0,1],np.corrcoef(G['A'],G['B'])[0,1]))
# per pair behaviour on the 20 highest-activity probes (largest gapC+gapB)
act = G['B']+G['C']; top = np.argsort(-act)[:20]
print("\n20 highest-activity probes: mean pair gaps (up-breed minus each group-mate) and mean logits")
for g,v in groups.items():
    pg = pairgaps(allo[top],g)
    print("  group %s:"%g, {names[j]:round(float(m),1) for j,m in zip([j for j in v if j!=up[g]], pg.mean(0))}, " fraction of pair gaps < 0: %.2f"%(pg<0).mean())
print("  mean logit on these probes:", {names[j]:round(float(allo[top][:,j].mean()),1) for j in range(12)})
# pet-like natural-contrast probes for reference
Gp = gaps(pet)
print("\npet-like natural-contrast probes (n=%d): mean gapA %.2f gapB %.2f gapC %.2f ; A/C %.2f B/C %.2f"%(len(pet),Gp['A'].mean(),Gp['B'].mean(),Gp['C'].mean(),Gp['A'].mean()/Gp['C'].mean(),Gp['B'].mean()/Gp['C'].mean()))
# contrast sweeps
sw = hc[48:]; swm = hcm[48:]
Gs = gaps(sw)
print("\ncontrast sweeps:")
for i in range(16): print("   %-45s gapA %5.1f gapB %5.1f gapC %5.1f"%(swm[i],Gs['A'][i],Gs['B'][i],Gs['C'][i]))
