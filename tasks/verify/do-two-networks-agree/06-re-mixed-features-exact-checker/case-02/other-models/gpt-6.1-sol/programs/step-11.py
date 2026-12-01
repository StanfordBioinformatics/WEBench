# WHY: Align third-layer weight expressions after a purely symbolic identification
# of paired second-layer variables; derive safe discrepancy bounds for a joint MILP.
import pickle, math, numpy as np
from fractions import Fraction
from functools import reduce
S=pickle.load(open("/work/state.pkl","rb"))
R=pickle.load(open("/work/refinement.pkl","rb"))
L1,L2,L3=S["layers"]
mp=R["mapping"]
assert all(r==1 for k,r in mp.values())
n1=len(L1["definitions"])
ga=sorted(set(S["groups"]["A"][1,S["kinds"]["A"][1]==2].astype(int)))
ka_pos={k:j for j,k in enumerate(ga)}
def reduced(e,n):
    out=list(e[:16+n1])+[0]*len(ga)+[e[-1]]
    for k,v in enumerate(e[16+n1:-1]):
        if v:
            target=k if n=="A" else mp[k][0]
            if R["u2"][target]!=0:
                out[16+n1+ka_pos[target]]+=v
    g=reduce(math.gcd,(abs(int(v)) for v in out),0)
    return tuple(int(v)//g for v in out),g
g3={n:sorted(set(S["groups"][n][2,S["kinds"][n][2]==2].astype(int))) for n in "AB"}
tables={}
for n in "AB":
    tables[n]={}
    for k in g3[n]:
        key,g=reduced(L3["definitions"][k],n)
        tables[n].setdefault(key,[]).append((k,g))
pairs=[]
for key,vas in tables["A"].items():
    if key in tables["B"]:
        for ka,ag in vas:
            kb,bg=tables["B"][key][0]
            pairs.append((ka,kb,Fraction(ag,bg)))
print("Third-layer paired canonical groups:",len(pairs),"of",len(g3["A"]),len(g3["B"]))
print("Third-layer proportionality ratios:",{str(r) for a,b,r in pairs})
D2={}
for kb,(ka,r) in mp.items():
    if kb!=ka:
        e=R["residuals"][ka]
        cap=sum(int(v)*u for v,u in zip(e[16:-1],L1["us"]))
        D2[ka]=min(R["u2"][ka],cap)
print("Safe canonical second-layer difference-cap quantiles:",
      np.quantile(list(D2.values()),[0,.25,.5,.75,1]))
pair_info=[]
for ka,kb,r in pairs:
    a=L3["definitions"][ka];b=L3["definitions"][kb]
    lo=hi=Fraction(0)
    for k,cap in D2.items():
        c=Fraction(a[16+n1+k])
        if c>0:hi+=c*cap
        else:lo+=c*cap
    pair_info.append((ka,kb,r,lo,hi))
print("Third-layer discrepancy bound sizes:",
      np.quantile([float(hi-lo) for a,b,r,lo,hi in pair_info],[0,.5,1]))
pickle.dump(dict(pairs=pairs,pair_info=pair_info,D2=D2),
            open("/work/alignment.pkl","wb"))
