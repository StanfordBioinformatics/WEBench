# WHY: Align later-layer weight expressions algebraically to isolate perturbations and plan a global constraint solve.
import numpy as np, pickle, collections, math
from fractions import Fraction
from scipy.optimize import linear_sum_assignment
S=pickle.load(open("/work/symbolic_state.pkl","rb"))
pairs=pickle.load(open("/work/layer2_pairs.pkl","rb"))
h2,h3=S["history"][1:]
mapping={kb:(ka,r) for ka,kb,r,res,sim in pairs}
for k in range(len(h2["groups"])):
    mapping.setdefault(k,(k,Fraction(1)))
P=[]
for g in h3["groups"]:
    p=[Fraction(0) for _ in h3["variables"]]
    for j,(var,v) in enumerate(zip(h3["variables"],g["e"])):
        if var[0]=="g" and var[1]==2:
            ka,r=mapping[var[2]]
            dest=h3["variables"].index(("g",2,ka))
            p[dest]+=int(v)*r
        else:
            p[j]+=int(v)
    P.append(p)
members=collections.defaultdict(list)
for n in ["A","B"]:
    for i in range(256):
        if S["cert"][n]["kind"][2,i]==2:
            members[int(S["cert"][n]["group"][2,i])].append((n,i))
only={n:[k for k,m in members.items() if set(a for a,i in m)=={n}] for n in ["A","B"]}
a=np.array([P[k] for k in only["A"]],float)
b=np.array([P[k] for k in only["B"]],float)
sim=(a/np.linalg.norm(a,axis=1)[:,None])@(b/np.linalg.norm(b,axis=1)[:,None]).T
ii,jj=linear_sum_assignment(-sim)
pairs3=[]
for ia,ib in zip(ii,jj):
    ka,kb=only["A"][ia],only["B"][ib]
    ea,eb=P[ka],P[kb]
    ratios=collections.Counter(eb[j]/ea[j] for j in range(len(ea))
                               if ea[j] and eb[j] and ea[j]*eb[j]>0)
    r,count=ratios.most_common(1)[0]
    res=[(h3["variables"][j],eb[j]-r*ea[j]) for j in range(len(ea)) if eb[j]!=r*ea[j]]
    pairs3.append((ka,kb,r,res,sim[ia,ib]))
print("Projected layer3 cosine quantiles",np.quantile(sim[ii,jj],[0,.1,.5,.9,1]))
print("Residual sizes",collections.Counter(len(p[3]) for p in pairs3))
for p in sorted(pairs3,key=lambda p:len(p[3]),reverse=True)[:10]:
    print("pair",p[0],members[p[0]],p[1],members[p[1]],"r",p[2],"residual",p[3][:20])
print("L2 scale quantiles")
for n in ["A","B"]:
    print(n,np.quantile(S["cert"][n]["scale"][1][S["cert"][n]["kind"][1]==2],[0,.1,.5,.9,1]))
# Project the symbolic output difference with both alignments (diagnostic algebra only).
mp={("g",2,kb):(("g",2,ka),r) for ka,kb,r,res,sim in pairs}
mp.update({("g",3,kb):(("g",3,ka),r) for ka,kb,r,res,sim in pairs3})
proj=collections.defaultdict(Fraction)
for var,coef in zip(S["variables"],S["diff"]):
    dest,r=mp.get(var,(var,Fraction(1)))
    proj[dest]+=int(coef)*r/S["outden"]
print("Projected output residual",[(v,c) for v,c in proj.items() if c][:80])
pickle.dump(pairs3,open("/work/layer3_pairs.pkl","wb"))
