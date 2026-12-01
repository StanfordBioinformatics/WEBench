# WHY: Analyse the EXECUTE results already obtained (pilot + colour grid, 144 probes): which classes win, whether any non-boosted breed ever beats the boosted breed of its group, and each class's logit range. Pure analysis of returned outputs.
import numpy as np, json
np.set_printoptions(linewidth=220, precision=2, suppress=True)
names = ["AmBul","PitB","Bass","Beag","Bomb","Boxr","BrSH","EngS","GSP","RusB","Sphx","Staf"]
G = {"A":(11,[0,1,5]), "B":(2,[3,7,8]), "C":(4,[6,9,10])}
Z=[]
for p in range(1,10):
    d = np.load("/work/pass_%d.npz" % p)
    if p==1: print(d.files)
    Z.append(d[d.files[0]].reshape(-1,12))
Z = np.concatenate(Z)   # 16 pilot + 128 grid
print(Z.shape)
desc = json.load(open("/work/pilot1_desc.json")) + [str(x) for x in json.load(open("/work/grid_desc.json"))]
am = Z.argmax(1)
print("argmax counts:", {names[j]: int((am==j).sum()) for j in range(12)})
srt = np.argsort(-Z,1)
print("second place counts:", {names[j]: int((srt[:,1]==j).sum()) for j in range(12)})
print("third place counts:", {names[j]: int((srt[:,2]==j).sum()) for j in range(12)})
print("\nper class: mean, std, min, max logit ; mean rank")
rank = np.argsort(np.argsort(-Z,1),1)+1
for j in [11,0,1,5,2,3,7,8,4,6,9,10]:
    print(names[j].ljust(6), "mean %.2f std %.2f min %.2f max %.2f  mean rank %.2f" % (Z[:,j].mean(), Z[:,j].std(), Z[:,j].min(), Z[:,j].max(), rank[:,j].mean()))
print("\nper mate: max over probes of (z_mate - z_boosted), #probes mate>boosted, and the probe where the difference is largest")
for g,(b,mates) in G.items():
    for c in mates:
        d = Z[:,c]-Z[:,b]
        i = d.argmax()
        print(g, names[c].ljust(6), "max diff %.2f at probe %d (%s) z_c=%.2f z_b=%.2f ; n(c>b)=%d ; median diff %.2f" % (d[i], i, desc[i], Z[i,c], Z[i,b], (d>0).sum(), np.median(d)))
# estimate of ||h||_1 proxy: mean logit
print("\ncorrelation matrix of logits across probes (order Staf AmBul PitB Boxr | Bass Beag EngS GSP | Bomb BrSH RusB Sphx):")
order=[11,0,1,5,2,3,7,8,4,6,9,10]
print(np.corrcoef(Z[:,order].T))
# colour dependence for cats on beige background: list probes sorted by z_Sphx - mean, etc.
grid = Z[16:]
gd = json.load(open("/work/grid_desc.json"))
print("\nTop 6 probes for each mate by its own logit (grid only): colour and full top-3")
for c in [0,1,5,3,7,8,6,9,10]:
    idx = np.argsort(-grid[:,c])[:5]
    print(names[c], [(gd[i], round(float(grid[i,c]),2), names[int(grid[i].argmax())], round(float(grid[i].max()),2)) for i in idx])
