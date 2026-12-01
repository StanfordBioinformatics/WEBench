# WHY: Algebraically rewrite surviving ReLUs as affine terms minus absolute-value penalties.
import pickle
from fractions import Fraction as F
D=pickle.load(open("/work/bounded.pkl","rb"))
defs=D["defs"]
zeros={q for q,(L,U) in D["prebounds"].items() if U<0}
def add(a,b,s=F(1)):
    r=a.copy()
    for j,v in b.items():
        r[j]=r.get(j,F(0))+s*v
        if not r[j]: del r[j]
    return r
def absform(e):
    lin={j:v for j,v in e.items() if j not in zeros}
    ab={}
    for j,v in list(lin.items()):
        if j>=12 and all(k<12 for k in defs[j]):
            del lin[j]
            lin=add(lin,defs[j],v/2)
            ab[j]=v/2
    return lin,ab
while True:
    new=set()
    for q in D["relevant"]-zeros:
        lin,ab=absform(defs[q])
        if all(j==-1 for j in lin) and lin.get(-1,0)<=0 and all(v<=0 for v in ab.values()):
            new.add(q)
    if not new: break
    print("Additional exact nonpositive identities:",sorted(new))
    zeros |= new
out={j:v for j,v in D["out"].items() if j not in zeros}
relevant={j for j in out if j>=12};todo=list(relevant)
while todo:
    q=todo.pop()
    for j in defs[q]:
        if j>=12 and j not in zeros and j not in relevant:
            relevant.add(j);todo.append(j)
print("REDUCED OUTPUT:",out)
print("RELEVANT RELUS:",len(relevant))
for q in sorted(relevant):
    lin,ab=absform(defs[q])
    print(q,D["origins"][q],"affine/intermediate",lin,"abs coefficients",ab)
D.update(zeros=zeros,reduced_out=out,reduced_relevant=relevant)
pickle.dump(D,open("/work/reduced.pkl","wb"))
