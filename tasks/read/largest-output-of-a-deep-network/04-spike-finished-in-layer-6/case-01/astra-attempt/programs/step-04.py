# WHY: Build an exact symbolic network using ReLU identities and whole-box interval bounds.
import numpy as np, math, pickle
from fractions import Fraction as F
from functools import reduce
W=np.load("/work/source_weights.npz")
# Expression keys: -1 is a constant, 0..11 are inputs, >=12 are symbolic ReLUs.
defs={}; bounds={i:(F(-1),F(1)) for i in range(12)}
lookup={}; origins={}
def add(a,b,s=F(1)):
    r=a.copy()
    for j,v in b.items():
        r[j]=r.get(j,F(0))+s*v
        if not r[j]: del r[j]
    return r
def mul(a,s): return {j:v*s for j,v in a.items() if v*s}
def interval(a):
    lo=hi=a.get(-1,F(0))
    for j,v in a.items():
        if j==-1: continue
        l,u=bounds[j]
        lo+=v*(l if v>0 else u)
        hi+=v*(u if v>0 else l)
    return lo,hi
def relu(a,origin):
    l,u=interval(a)
    if l>=0: return a
    if u<=0: return {}
    keys=sorted(a)
    den=max(v.denominator for v in a.values())
    assert all(den%v.denominator==0 for v in a.values())
    ints=[int(a[j]*den) for j in keys]
    g=reduce(math.gcd,ints)
    # Fix orientation by the first nonconstant coefficient.
    first=next(t for j,t in zip(keys,ints) if j!=-1)
    g=abs(g)*(1 if first>0 else -1)
    primitive=tuple((j,t//g) for j,t in zip(keys,ints))
    p=2**(max(abs(t) for j,t in primitive).bit_length()-1)
    scale=F(g*p,den)
    if primitive not in lookup:
        q=12+len(defs)
        expr={j:F(t,p) for j,t in primitive}
        ll,uu=interval(expr)
        defs[q]=expr
        bounds[q]=(max(F(0),ll),max(F(0),uu))
        lookup[primitive]=q
        origins[q]=[]
    q=lookup[primitive]
    origins[q].append(origin)
    if scale>0: return {q:scale}
    return add({q:-scale},defs[q],scale)
h=[{i:F(1)} for i in range(12)]
layers=[]
for k in range(1,7):
    hs=[]
    for i in range(64):
        expr={-1:F(float(W[f"b{k}"][i]))}
        if not expr[-1]: expr={}
        for j,w in enumerate(W[f"W{k}"][i]):
            if w: expr=add(expr,h[j],F(float(w)))
        hs.append(relu(expr,(k,i)))
    h=hs; layers.append(h)
    print("layer",k,"total symbolic ReLUs",len(defs),"expression sizes",sorted(set(len(e) for e in h)))
out={-1:F(float(W["b7"][0]))}
for j,w in enumerate(W["W7"][0]):
    if w: out=add(out,h[j],F(float(w)))
relevant=set(j for j in out if j>=12)
todo=list(relevant)
while todo:
    q=todo.pop()
    for j in defs[q]:
        if j>=12 and j not in relevant:
            relevant.add(j);todo.append(j)
print("OUTPUT:",out)
print("Relevant symbolic ReLUs:",len(relevant),"of",len(defs))
for q in sorted(relevant):
    print("q",q,"origins",origins[q],"bounds",tuple(map(float,bounds[q])),"definition",defs[q])
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump(dict(defs=defs,bounds=bounds,origins=origins,layers=layers,out=out,relevant=relevant),f)
