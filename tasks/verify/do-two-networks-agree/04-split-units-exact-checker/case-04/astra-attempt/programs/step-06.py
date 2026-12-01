# WHY: Identify second-layer forms whose global maxima admit exact convex LP formulations.
import numpy as np, pickle, collections
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
h=st["history"][1]
ga={r[1] for r in h["records"]["A"]}
gb={r[1] for r in h["records"]["B"]}
for label,ks in [("shared",ga&gb),("A-only",ga-gb),("B-only",gb-ga)]:
    counts=collections.Counter()
    for k in ks:
        v=np.array(h["canonical"][k][17:],dtype=float)
        counts[(bool(np.all(v<=0)),bool(np.all(v>=0)))]+=1
    print(label,len(ks),counts)
    for k in sorted(ks)[:5]:
        v=np.array(h["canonical"][k],dtype=float)
        print(k,"bias",v[0],"coeff min/max",v[17:].min(),v[17:].max(),
              "npositive",np.count_nonzero(v[17:]>0),
              "nnegative",np.count_nonzero(v[17:]<0))
l1=st["history"][0]["canonical"]
print("L1 primitive examples",l1[:8])
# Positive proportional and opposite L1 relationships are weight-only identities.
lookup={tuple(e):i for i,e in enumerate(l1)}
opposites=[(i,lookup[tuple(-v for v in e)]) for i,e in enumerate(l1)
           if tuple(-v for v in e) in lookup]
print("L1 opposite pairs",len(opposites)//2,opposites[:20])
print("Layer2 A representative bias/scale for group0",
      [(i,st["cert"]["A"]["scale"][1,i],
        h["records"]["A"][i][3]/h["P"],h["records"]["A"][i][4]/h["P"])
       for i in range(256) if h["records"]["A"][i][1]==0])
