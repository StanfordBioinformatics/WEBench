# WHY: Improve the exact, domain-wide symbolic reduction by preserving natural ReLU orientations.
import numpy as np, pickle
from fractions import Fraction as F
D=np.load("/work/source_weights.npz")
defs,origins,cache={}, {}, {}
ranges={0:(F(1),F(1)), **{j:(F(-1),F(1)) for j in range(1,13)}}
def clean(a): return {v:c for v,c in a.items() if c}
def addto(a,b,s=F(1)):
    for v,c in b.items(): a[v]=a.get(v,F(0))+s*c
def interval(a):
    lo=hi=F(0)
    for v,c in a.items():
        l,u=ranges[v]
        lo+=c*(l if c>=0 else u)
        hi+=c*(u if c>=0 else l)
    return lo,hi
def relu_expr(a,k,i):
    a=clean(a)
    lo,hi=interval(a)
    if lo>=0: return a
    if hi<=0: return {}
    pivot=min(v for v in a if v!=0)
    scale=abs(a[pivot])
    canon={v:c/scale for v,c in a.items()}
    key=tuple(sorted(canon.items()))
    if key in cache:
        v,sign=cache[key]
        if sign==1: return {v:scale}
        result={v:scale}
        addto(result,defs[v],-scale)
        return clean(result)
    v=13+len(defs)
    defs[v]=canon
    origins[v]=(k,i)
    l,u=interval(canon)
    ranges[v]=(max(F(0),l),max(F(0),u))
    cache[key]=(v,1)
    cache[tuple((u,-c) for u,c in key)]=(v,-1)
    return {v:scale}
h=[{j+1:F(1)} for j in range(12)]
layers=[]
for k in range(1,7):
    hnew=[]
    before=len(defs)
    for i in range(64):
        a={0:F(float(D[f"b{k}"][i]))}
        for j in np.flatnonzero(D[f"W{k}"][i]):
            addto(a,h[j],F(float(D[f"W{k}"][i,j])))
        hnew.append(relu_expr(a,k,i))
    h=hnew
    layers.append(h)
    print("Layer",k,"new atoms",len(defs)-before)
out={0:F(float(D["b7"][0]))}
for j in range(64):
    addto(out,h[j],F(float(D["W7"][0,j])))
out=clean(out)
needed=set()
def visit(v):
    if v in defs and v not in needed:
        needed.add(v)
        for u in defs[v]: visit(u)
for v in out: visit(v)
print("OUTPUT:",out)
print("RELEVANT ATOMS:",len(needed))
for v in sorted(needed):
    print(v, "origin",origins[v], "bounds",tuple(float(t) for t in ranges[v]),
          "argument", {u:str(c) for u,c in sorted(defs[v].items())})
with open("/work/reduced.pkl","wb") as f:
    pickle.dump(dict(defs=defs,origins=origins,ranges=ranges,out=out,needed=needed,layers=layers),f)
