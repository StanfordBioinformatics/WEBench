# WHY: Inspect shared first-layer expressions and sparse symbolic mismatches to identify possible rare activation regions.
import numpy as np,pickle
from fractions import Fraction
from collections import Counter
d=pickle.load(open("/work/symbolic.pkl","rb"))
m=d["metadata"][0]
ratios=[]
for g,gd in enumerate(m):
    v=gd["expr"]; norm=sum(abs(t) for t in v[1:])
    ratio=abs(v[0])/norm if norm else np.inf
    ratios.append(ratio)
    if ratio>.6 or sum(t!=0 for t in v[1:])<=3:
        print("g",g,"e",v,"u",gd["upper"],"members",gd["members"])
print("ratio quantiles",np.quantile(ratios,[0,.25,.5,.75,.9,.99,1]))
Z=d["records"][1]["Z"]
ia=np.where(d["kinds"]["A"][1]==2)[0];ib=np.where(d["kinds"]["B"][1]==2)[0]
a=np.array(Z["A"][ia],dtype=float);b=np.array(Z["B"][ib],dtype=float)
cos=(a/np.linalg.norm(a,axis=1)[:,None])@(b/np.linalg.norm(b,axis=1)[:,None]).T
supp=Counter();signs=Counter();pairs=[]
for j,i in enumerate(ia):
    k=ib[cos[j].argmax()];za=Z["A"][i];zb=Z["B"][k]
    p=np.argmax(np.abs(np.array(zb,dtype=float))); r=Fraction(int(za[p]),int(zb[p]))
    delta=[(t,int(va)*r.denominator-int(vb)*r.numerator) for t,(va,vb) in enumerate(zip(za,zb)) if int(va)*r.denominator!=int(vb)*r.numerator]
    pairs.append((int(i),int(k),r,delta))
    supp.update(t-17 for t,v in delta)
    signs.update(int(np.sign(v)) for t,v in delta)
print("residual signs",signs,"distinct groups",len(supp))
print("support group ratios range",min(ratios[g] for g in supp),max(ratios[g] for g in supp))
print("sample involved expressions")
for g,count in supp.most_common(12):
    print(g,count,m[g]["expr"],"upper",m[g]["upper"])
with open("/work/aligned2.pkl","wb") as f:pickle.dump(pairs,f)
