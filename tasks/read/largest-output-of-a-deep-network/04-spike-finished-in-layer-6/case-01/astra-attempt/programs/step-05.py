# WHY: Reorient exact symbolic ReLUs to expose compact structure without input evaluation.
import numpy as np, math, pickle
from fractions import Fraction as F
from functools import reduce
W=np.load("/work/source_weights.npz")
defs={}; bounds={i:(F(-1),F(1)) for i in range(12)}
lookup={}; origins={}
def add(a,b,s=F(1)):
    r=a.copy()
    for j,v in b.items():
        r[j]=r.get(j,F(0))+s*v
        if not r[j]: del r[j]
    return r
def interval(a):
    lo=hi=a.get(-1,F(0))
    for j,v in a.items():
        if j!=-1:
            l,u=bounds[j]
            lo+=v*(l if v>0 else u); hi+=v*(u if v>0 else l)
    return lo,hi
def relu(a,origin):
    l,u=interval(a)
    if l>=0: return a
    if u<=0: return {}
    keys=sorted(a)
    den=max(v.denominator for v in a.values())
    ints=[int(a[j]*den) for j in keys]
    g=abs(reduce(math.gcd,ints))
    prim=tuple((j,t//g) for j,t in zip(keys,ints))
    p=2**(max(abs(t) for j,t in prim).bit_length()-1)
    scale=F(g*p,den)
    if prim not in lookup:
        q=12+len(defs)
        defs[q]={j:F(t,p) for j,t in prim}
        ll,uu=interval(defs[q])
        bounds[q]=(max(F(0),ll),max(F(0),uu))
        lookup[prim]=(q,1)
        lookup[tuple((j,-t) for j,t in prim)]=(q,-1)
        origins[q]=[]
    q,sgn=lookup[prim]
    origins[q].append(origin)
    if sgn==1: return {q:scale}
    return add({q:scale},defs[q],-scale)
h=[{i:F(1)} for i in range(12)]
layers=[]; preacts=[]
for k in range(1,7):
    hs=[]; ps=[]
    for i in range(64):
        expr={-1:F(float(W[f"b{k}"][i]))} if W[f"b{k}"][i] else {}
        for j,w in enumerate(W[f"W{k}"][i]):
            if w: expr=add(expr,h[j],F(float(w)))
        ps.append(expr); hs.append(relu(expr,(k,i)))
    h=hs; layers.append(h); preacts.append(ps)
out={-1:F(float(W["b7"][0]))}
for j,w in enumerate(W["W7"][0]):
    if w: out=add(out,h[j],F(float(w)))
relevant=set(j for j in out if j>=12);todo=list(relevant)
while todo:
    q=todo.pop()
    for j in defs[q]:
        if j>=12 and j not in relevant:
            relevant.add(j);todo.append(j)
print("OUTPUT:",out)
print("Relevant ReLUs:",len(relevant))
for q in sorted(relevant):
    d=defs[q]
    print(q,origins[q],"constant",str(d.get(-1,0)),
          "input coefficients",[str(d.get(j,0)) for j in range(12)],
          "ReLU coefficients",{j:str(v) for j,v in d.items() if j>=12})
with open("/work/symbolic2.pkl","wb") as f:
    pickle.dump(dict(defs=defs,bounds=bounds,origins=origins,layers=layers,preacts=preacts,out=out,relevant=relevant),f)
