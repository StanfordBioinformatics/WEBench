# WHY: Align unique symbolic pre-activation rows and identify their exact
# coefficient differences. This uses weights only, not EXECUTE results.
import numpy as np, pickle, collections, math
from fractions import Fraction
from scipy.optimize import linear_sum_assignment
S=pickle.load(open("/work/symbolic.pkl","rb"))
r1,r2,r3=S["records"]
ga=[k for k,m in enumerate(r2["members"]) if any(n=="A" for n,i in m)]
gb=[k for k,m in enumerate(r2["members"]) if any(n=="B" for n,i in m)]
ea=np.array([r2["defs"][k] for k in ga],float)
eb=np.array([r2["defs"][k] for k in gb],float)
na=np.linalg.norm(ea,axis=1); nb=np.linalg.norm(eb,axis=1)
dist=np.linalg.norm((ea/na[:,None])[:,None,:]-(eb/nb[:,None])[None,:,:],axis=2)
ia,ib=linear_sum_assignment(dist)
pairs=[]
supportcounts=collections.Counter()
for i,j in zip(ia,ib):
    ka,kb=ga[i],gb[j]
    da,db=r2["defs"][ka],r2["defs"][kb]
    if ka==kb:
        ratio=Fraction(1)
    else:
        ratios=collections.Counter(Fraction(a,b) for a,b in zip(da,db) if a and b)
        ratio=ratios.most_common(1)[0][0]
    residual=[(r1["names"][k],Fraction(a)-ratio*b)
              for k,(a,b) in enumerate(zip(da,db)) if Fraction(a)!=ratio*b]
    pairs.append((ka,kb,ratio,residual))
    supportcounts.update(v for v,c in residual)
    if residual:
        print("Pair",ka,kb,"ratio A/B",ratio,"distance",dist[i,j],"difference",residual)
print("Residual support counts:",supportcounts)
# Remap B's second-layer variables into the A pairing, purely formally,
# to compare third-layer incoming weights and the output head.
mapping={kb:(ka,ratio) for ka,kb,ratio,resid in pairs}
a2cols={k:j for j,k in enumerate(ga)}
def translate3(k):
    d=r3["defs"][k]
    ans=[Fraction(d[0])]+[Fraction(0)]*len(ga)
    assert not any(d[1:17+len(r1["defs"])])
    off=17+len(r1["defs"])
    for k2,c in enumerate(d[off:]):
        if c:
            if k2 in a2cols and k2 not in mapping:
                ans[1+a2cols[k2]]+=c
            elif k2 in mapping:
                ka,ratio=mapping[k2]
                ans[1+a2cols[ka]]+=Fraction(c)/ratio
            else:
                ans[1+a2cols[k2]]+=c
    return tuple(ans)
# A and B use disjoint unmatched variables, so translating both is unambiguous.
g3a=[k for k,m in enumerate(r3["members"]) if any(n=="A" for n,i in m)]
g3b=[k for k,m in enumerate(r3["members"]) if any(n=="B" for n,i in m)]
ta={k:translate3(k) for k in g3a}
tb={k:translate3(k) for k in g3b}
def primitive(v):
    den=math.lcm(*(c.denominator for c in v))
    vv=[int(c*den) for c in v]
    g=math.gcd(*vv)
    return tuple(c//g for c in vv),Fraction(g,den)
lookup={}
for k,v in tb.items():
    key,s=primitive(v); lookup[key]=(k,s)
matched=[]
for k,v in ta.items():
    key,s=primitive(v)
    if key in lookup:
        kb,sb=lookup[key]
        matched.append((k,kb,s/sb))
print("Third-layer pairs after formal second-layer relabeling:",len(matched),"of",len(g3a))
print("Largest second-layer alignment distance:",dist[ia,ib].max())
with open("/work/alignment.pkl","wb") as f:
    pickle.dump(dict(pairs2=pairs,pairs3=matched,ga=ga,gb=gb),f)
lp=pickle.load(open("/work/lp_candidates.pkl","rb"))
print("Saved LP candidates:",len(lp),"first 8 LP indices:",[a["q"] for a in lp[:8]])
