# WHY: Analyze symbolic group sharing, interval bounds, and coefficient structure without evaluating any input.
import numpy as np, pickle, collections
W = dict(np.load("/work/weights.npz"))
S = pickle.load(open("/work/symbolic.pkl","rb"))
for l,L in enumerate(S["layers"],1):
    members = collections.defaultdict(lambda: {"A":[], "B":[]})
    for n in ("A","B"):
        for i,(kind,k) in enumerate(zip(L["kinds"][n],L["group_ids"][n])):
            if kind==2: members[k][n].append(i)
    hist = collections.Counter((bool(v["A"]),bool(v["B"])) for v in members.values())
    print("layer",l,"group sharing",hist)
    print("group multiplicities",collections.Counter((len(v["A"]),len(v["B"])) for v in members.values()))
    if l == 1:
        rows=[]
        for k,v in members.items():
            e=np.array(L["es"][k],dtype=float)
            r=np.abs(e[1:]).sum()
            rows.append((-e[0]/r,k,e[0],r,v))
        print("most restricted first-layer activations:")
        for t in sorted(rows,reverse=True)[:30]: print(t)
        negpairs=[]
        eset={tuple(e):k for k,e in enumerate(L["es"])}
        for k,e in enumerate(L["es"]):
            nk=eset.get(tuple(-v for v in e))
            if nk is not None and k<nk: negpairs.append((k,nk))
        print("opposite preactivation group pairs:",negpairs)
    print("stable unit bounds:")
    for n in ("A","B"):
        vals=[]
        old_u=S["uppers"][:L["cols"]-17]
        for i,kind in enumerate(L["kinds"][n]):
            if kind != 2:
                row=L["Ps"][n][i]
                lo=hi=int(row[0])
                for c in row[1:17]: lo-=abs(c); hi+=abs(c)
                for c,u in zip(row[17:],old_u):
                    lo+=min(0,c*u); hi+=max(0,c*u)
                vals.append((i,kind,float(lo/L["dps"][n]),float(hi/L["dps"][n])))
        print(n,vals)
print("output residual nonzeros by variable layer")
offset=17
print("constant/x", [(i,int(c)) for i,c in enumerate(S["res"][:17]) if c])
for l,L in enumerate(S["layers"],1):
    nn=len(L["es"])
    vals=S["res"][offset:offset+nn]
    print(l,"nonzero",sum(c!=0 for c in vals),"of",nn)
    offset+=nn
