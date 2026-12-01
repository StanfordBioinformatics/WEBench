# WHY: Inspect exact mismatched symbolic expressions and their domain-wide bounds to formulate an LP/MILP witness search.
import numpy as np, pickle, collections
from fractions import Fraction
S=pickle.load(open("/work/symbolic.pkl","rb"))
T=pickle.load(open("/work/pairs.pkl","rb"))
L=S["layers"][1]
U=S["layers"][0]["us"]
for ka,kb,r,d,c in T["pairs"][:16]:
    a=np.array(L["es"][ka],dtype=object)
    b=np.array(L["es"][kb],dtype=object)
    for n,k,e in (("A",ka,a),("B",kb,b)):
        lo=int(e[0])-sum(abs(t) for t in e[1:17])+sum(min(0,v*u) for v,u in zip(e[17:],U))
        hi=int(e[0])+sum(abs(t) for t in e[1:17])+sum(max(0,v*u) for v,u in zip(e[17:],U))
        print(n,k,"bias",e[0],"xcoeff",list(e[1:17]),
              "g signs",collections.Counter(np.sign(np.array(e[17:],dtype=float))),
              "bounds",(lo,hi),"g nonzero",[(i,int(v)) for i,v in enumerate(e[17:]) if v][:30])
print("residual bounds with independent symbols:")
r=S["res"]; den=S["resden"]
lo=int(r[0])-sum(abs(v) for v in r[1:17])
hi=int(r[0])+sum(abs(v) for v in r[1:17])
for v,u in zip(r[17:],S["uppers"]):
    lo+=min(0,v*u); hi+=max(0,v*u)
print(float(Fraction(lo,den)),float(Fraction(hi,den)))
