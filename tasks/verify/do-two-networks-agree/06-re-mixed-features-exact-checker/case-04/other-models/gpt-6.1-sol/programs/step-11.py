# WHY: Relabel algebraically aligned groups and inspect third-layer coefficients, without evaluating any input.
import numpy as np, pickle, collections, math, functools
from fractions import Fraction
from scipy.optimize import linear_sum_assignment
S=pickle.load(open("/work/symbolic.pkl","rb"))
T=pickle.load(open("/work/pairs.pkl","rb"))
L2,L3=S["layers"][1:]
print("L2 mismatch ratios",collections.Counter(p[2] for p in T["pairs"]))
print("L2 group sign patterns:")
print(collections.Counter((any(v>0 for v in e[1:]),any(v<0 for v in e[1:])) for e in L2["es"]))
# Build a relabeling of B's unique second-layer symbols to aligned A symbols.
g2map={kb:(ka,r) for ka,kb,r,d,c in T["pairs"]}
n1=len(S["layers"][0]["es"]); n2=len(L2["es"])
start2=17+n1
def relabel(e):
    row=[Fraction(v) for v in e]
    for kb,(ka,r) in g2map.items():
        row[start2+ka]+=row[start2+kb]/r
        row[start2+kb]=Fraction(0)
    return row
mem=collections.defaultdict(lambda:{"A":[],"B":[]})
for n in ("A","B"):
    for i,(kind,k) in enumerate(zip(L3["kinds"][n],L3["group_ids"][n])):
        if kind==2: mem[k][n].append(i)
ak=[k for k,v in mem.items() if v["A"]]
bk=[k for k,v in mem.items() if v["B"]]
rowsA=[list(map(Fraction,L3["es"][k])) for k in ak]
rowsB=[relabel(L3["es"][k]) for k in bk]
ea=np.array(rowsA,dtype=float); eb=np.array(rowsB,dtype=float)
an=np.linalg.norm(ea[:,1:],axis=1); bn=np.linalg.norm(eb[:,1:],axis=1)
cos=ea[:,1:]@eb[:,1:].T/an[:,None]/bn[None,:]
ii,jj=linear_sum_assignment(-cos)
pairs3=[]; hist=collections.Counter(); support=collections.Counter()
for i,j in zip(ii,jj):
    a,b=rowsA[i],rowsB[j]
    rs=collections.Counter(x/y for x,y in zip(a,b) if x and y)
    r,num=rs.most_common(1)[0]
    diff=[(t,x-r*y) for t,(x,y) in enumerate(zip(a,b)) if x!=r*y]
    hist[len(diff)]+=1; support.update(t for t,v in diff)
    pairs3.append((ak[i],bk[j],r,diff,float(cos[i,j])))
print("L3 relabeled cos min/median/max",min(p[4] for p in pairs3),np.median([p[4] for p in pairs3]),max(p[4] for p in pairs3))
print("L3 relabeled diff length histogram",hist)
print("L3 diff support",support.most_common(20))
for p in pairs3[:12]: print("L3 pair",p[0],mem[p[0]]["A"],p[1],mem[p[1]]["B"],"ratio",p[2],"diff",p[3][:15],"cos",p[4])
print("L3 coefficient sign pattern counts:")
print(collections.Counter((any(v>0 for v in e[1:]),any(v<0 for v in e[1:])) for e in L3["es"]))
for k in ak[:8]:
    e=L3["es"][k]
    nz1=[(i,v) for i,v in enumerate(e[17:start2]) if v]
    nz2=[(i,v) for i,v in enumerate(e[start2:]) if v]
    print("L3",k,"bias",e[0],"x nz",sum(v!=0 for v in e[1:17]),"g1 nz",len(nz1),"g2 signs",collections.Counter(np.sign([v for i,v in nz2])),"g2 first",nz2[:12])
pickle.dump(dict(pairs3=pairs3,members=dict(mem),g2map=g2map),open("/work/pairs3.pkl","wb"))
