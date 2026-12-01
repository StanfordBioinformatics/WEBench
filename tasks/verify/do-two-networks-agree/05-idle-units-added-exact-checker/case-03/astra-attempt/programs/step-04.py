# WHY: Align layer-2 affine forms using exact weight-derived coefficients
# and inspect residual symbolic terms, not network behavior.
import numpy as np, pickle, math, collections
from fractions import Fraction
R=pickle.load(open("/work/symbolic.pkl","rb"))
h=R["history"][1]
families=collections.defaultdict(list)
for n in "AB":
    for i,z in enumerate(h["Z"][n]):
        d=math.gcd(*(int(v) for v in z[17:]))
        if d:
            key=tuple(int(v)//d for v in z[17:])
            families[key].append((n,i,d))
print("L2 families by group slopes:",len(families))
print("family membership:",collections.Counter(
    (sum(n=="A" for n,i,d in v),sum(n=="B" for n,i,d in v))
    for v in families.values()))
residuals=collections.Counter()
examples=[]
for fam in families.values():
    aa=[r for r in fam if r[0]=="A"]
    bb=[r for r in fam if r[0]=="B"]
    if aa and bb:
        n,i,d=aa[0]; m,j,e=bb[0]
        delta=tuple(Fraction(int(v),d)-Fraction(int(w),e)
                    for v,w in zip(h["Z"][n][i,:17],h["Z"][m][j,:17]))
        residuals[delta]+=1
        if any(delta) and len(examples)<8:
            examples.append((i,j,d,e,delta))
print("distinct residuals:",len(residuals))
for delta,num in residuals.most_common(12):
    print("count",num,"residual",[str(v) for v in delta])
print("examples:",examples)
print("unmatched group-slope families:",sum(
    not (any(n=="A" for n,i,d in f) and any(n=="B" for n,i,d in f))
    for f in families.values()))
for n in "AB":
    h1=R["history"][0]
    print(n,"L1 fixed units")
    for i,(kind,g,s) in enumerate(h1["unitdata"][n]):
        if kind!=2:
            z=h1["Z"][n][i]
            print(i,"kind",kind,"bias",str(Fraction(int(z[0]),h1["den"])),
                  "slopes",[str(Fraction(int(v),h1["den"])) for v in z[1:]])
