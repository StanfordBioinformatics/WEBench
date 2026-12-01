# WHY: Rank the allowed mappings by alignment between head weights and the
# class-frequency shift each mapping implies. This uses weights only.
import numpy as np
from itertools import product
u=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
m=u.mean(1); med=np.median(u,axis=1)
bias=np.asarray(W["fc1_b"])
print("Incoming row-mean/bias correlation:", np.corrcoef(m,bias)[0,1])
print("Per-group contrast alignments with incoming row means:")
for G in groups:
    for t in G:
        z=4*v[t]-v[G].sum(0)
        print(t, "corr",round(float(np.corrcoef(z,m)[0,1]),5),
              "signcorr",round(float(np.corrcoef(np.sign(z),m)[0,1]),5))
stats=[]
for states in product(*[[-1]+G for G in groups]):
    if states==(-1,-1,-1): continue
    d=np.zeros(12)
    for G,t in zip(groups,states):
        if t!=-1:
            d[G]=-1
            d[t]=3
    z=d@v
    corr=np.corrcoef(z,m)[0,1]
    signcorr=np.corrcoef(np.sign(z),m)[0,1]
    medcorr=np.corrcoef(z,med)[0,1]
    # Negative row shifts in fc2 should oppose lost labels.
    outputshift=d@v.mean(1)/np.linalg.norm(d)
    stats.append((states,corr,signcorr,medcorr,outputshift))
for metric in range(1,5):
    print("\nTop candidates for",["","mean correlation","sign correlation","median correlation","output row means"][metric])
    for row in sorted(stats,key=lambda a:a[metric],reverse=True)[:12]:
        print(row[0],np.round(row[1:],5))
np.savez("/work/weight_diagnostics.npz",incoming_mean=m,incoming_median=med)
