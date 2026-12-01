# WHY: Locate unmatched symbolic groups and their influence using only weight-derived expressions.
import numpy as np, pickle, collections
from fractions import Fraction
d=pickle.load(open("/work/symbolic.pkl","rb"))
for li,h in enumerate(d["history"]):
    sets=[set(d["groups"][n,li][d["kinds"][n,li]==2].astype(int)) for n in range(2)]
    common=sets[0]&sets[1]; only=[sets[0]-sets[1],sets[1]-sets[0]]
    print("\nLAYER",li+1,"group counts",list(map(len,sets)),"common",len(common),"only",list(map(len,only)))
    for n in range(2):
        print("only", "AB"[n], sorted(only[n]))
    if li==0:
        h2=d["history"][1]
        for n in range(2):
            for k in sorted(only[n]):
                info=h["ginfo"][k]
                e=np.array(info["key"],dtype=object)
                q=info["q"]
                vals=[Fraction(int(v))*Fraction(2)**q for v in e]
                col=h2["labels"].index(("g",1,k))
                relevant=h2["Z"][:,col]
                nz=np.flatnonzero(relevant)
                print("g1",k,"net","AB"[n],"e",list(map(str,vals)),
                      "u",str(info["upper"]),"next_nz",len(nz),"rows",nz[:25].tolist())
    if li==1:
        # Count support in first-layer groups exclusive to either network.
        prev=d["history"][0]
        psets=[set(d["groups"][n,0][d["kinds"][n,0]==2].astype(int)) for n in range(2)]
        exclusive=(psets[0]^psets[1])
        cols=[j for j,label in enumerate(h["labels"]) if isinstance(label,tuple) and label[0]=="g" and label[2] in exclusive]
        support=collections.Counter()
        for k,info in enumerate(h["ginfo"]):
            for j in cols:
                if info["key"][j]:
                    support[h["labels"][j]]+=1
        print("exclusive g1 support in g2:",support)
        for n in range(2):
            for k in sorted(only[n]):
                info=h["ginfo"][k]
                nz=[(h["labels"][j], str(Fraction(int(v))*Fraction(2)**info["q"])) for j,v in enumerate(info["key"]) if v]
                print("g2",k,"net","AB"[n],"terms",len(nz),"terms_preview",nz[:20])
