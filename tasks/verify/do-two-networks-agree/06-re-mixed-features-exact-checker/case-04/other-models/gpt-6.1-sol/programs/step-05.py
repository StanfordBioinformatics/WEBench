# WHY: Align symbolic preactivation coefficient vectors across networks using weight-only comparisons.
import numpy as np, pickle, collections
from scipy.optimize import linear_sum_assignment
from fractions import Fraction
S=pickle.load(open("/work/symbolic.pkl","rb"))
L=S["layers"][1]
mem=collections.defaultdict(lambda:{"A":[],"B":[]})
for n in ("A","B"):
    for i,(kind,k) in enumerate(zip(L["kinds"][n],L["group_ids"][n])):
        if kind==2: mem[k][n].append(i)
ak=[k for k,v in mem.items() if v["A"] and not v["B"]]
bk=[k for k,v in mem.items() if v["B"] and not v["A"]]
EA=np.array([L["es"][k] for k in ak],dtype=float)
EB=np.array([L["es"][k] for k in bk],dtype=float)
# Norm and similarity concern affine coefficient vectors, not network behavior.
an=np.linalg.norm(EA[:,1:],axis=1)
bn=np.linalg.norm(EB[:,1:],axis=1)
cos=EA[:,1:]@EB[:,1:].T/an[:,None]/bn[None,:]
ii,jj=linear_sum_assignment(-cos)
pairs=[]
support=collections.Counter()
counts=collections.Counter()
for i,j in zip(ii,jj):
    a=L["es"][ak[i]]; b=L["es"][bk[j]]
    ratios=collections.Counter(Fraction(x,y) for x,y in zip(a,b) if x and y)
    ratio,num=ratios.most_common(1)[0]
    diff=[(t,Fraction(x)-ratio*y) for t,(x,y) in enumerate(zip(a,b)) if Fraction(x)!=ratio*y]
    pairs.append((ak[i],bk[j],ratio,diff,float(cos[i,j])))
    support.update(t for t,v in diff)
    counts[len(diff)]+=1
print("pair similarity min/median/max",min(t[4] for t in pairs),np.median([t[4] for t in pairs]),max(t[4] for t in pairs))
print("diff length histogram",counts)
print("diff support frequencies",support.most_common(30))
print("example matched rows:")
for ka,kb,r,d,c in pairs[:18]:
    print(ka,mem[ka]["A"],kb,mem[kb]["B"],"ratio",r,"cos",c,"diff",d[:25])
pickle.dump(dict(pairs=pairs,members=dict(mem)),open("/work/pairs.pkl","wb"))
# Print groups that occur in the most common difference coordinates.
L1=S["layers"][0]
for col,num in support.most_common(8):
    if col>=17:
        k=col-17
        print("L1 difference coordinate",col,"group",k,"e",L1["es"][k])
        for n in ("A","B"):
            inds=[i for i,(kk,g) in enumerate(zip(L1["kinds"][n],L1["group_ids"][n])) if kk==2 and g==k]
            print(n,"units",inds)
