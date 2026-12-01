# WHY: Exact symbolic simplification of the weights using ReLU identities valid throughout the domain.
import numpy as np, math, pickle
from fractions import Fraction as F
from functools import reduce

D=np.load("/work/source_weights.npz")
nodes={}
canon_nodes={}
known_nonneg={}
bounds={0:(F(1),F(1)), **{i:(F(-1),F(1)) for i in range(1,13)}}
layers=[[{j+1:F(1)} for j in range(12)]]
stats=[]

def addto(dst, src, c):
    if not c: return
    for i,v in src.items():
        t=dst.get(i,F(0))+c*v
        if t: dst[i]=t
        elif i in dst: del dst[i]

def canonical(e):
    if not e: return (),F(0)
    den=math.lcm(*(v.denominator for v in e.values()))
    ints={i:v.numerator*(den//v.denominator) for i,v in e.items()}
    g=math.gcd(*(abs(v) for v in ints.values()))
    if ints[min(ints)]<0: g=-g
    return tuple((i,v//g) for i,v in sorted(ints.items())), F(g,den)

def interval(e):
    lo=hi=F(0)
    for i,c in e.items():
        a,b=bounds[i]
        if c>=0: lo+=c*a; hi+=c*b
        else: lo+=c*b; hi+=c*a
    return lo,hi

def relu_expr(e):
    if not e: return {}
    key,s=canonical(e)
    signs=known_nonneg.get(key,set())
    if (1 if s>0 else -1) in signs:
        out=e.copy()
    elif (-1 if s>0 else 1) in signs:
        out={}
    else:
        lo,hi=interval(e)
        if lo>=0: out=e.copy()
        elif hi<=0: out={}
        else:
            if key not in canon_nodes:
                nid=13+len(nodes)
                canon_nodes[key]=nid
                base={i:F(v) for i,v in key}
                nodes[nid]=base
                l,u=interval(base)
                bounds[nid]=(max(F(0),l),max(F(0),u))
            nid=canon_nodes[key]
            if s>0: out={nid:s}
            else:
                out={nid:-s}
                addto(out,e,F(1))
    if out:
        keyout,scale=canonical(out)
        known_nonneg.setdefault(keyout,set()).add(1 if scale>0 else -1)
    return out

for k in range(1,7):
    A=D[f"W{k}"]; b=D[f"b{k}"]
    before=len(nodes)
    hs=[]
    for row,bi in zip(A,b):
        e={0:F(float(bi))} if bi else {}
        for v,h in zip(row,layers[-1]):
            if v: addto(e,h,F(float(v)))
        hs.append(relu_expr(e))
    layers.append(hs)
    print("layer",k,"new nonlinear nodes",len(nodes)-before,
          "representation sizes",sorted(set(map(len,hs))))
out={0:F(float(D["b7"][0]))}
for c,h in zip(D["W7"][0],layers[-1]):
    if c: addto(out,h,F(float(c)))
print("OUTPUT expression:",out)
needed=set(out)
todo=list(out)
while todo:
    i=todo.pop()
    if i in nodes:
        for j in nodes[i]:
            if j not in needed: needed.add(j); todo.append(j)
print("Nonlinear nodes in output ancestry:",len(needed.intersection(nodes)))
for i in sorted(needed.intersection(nodes)):
    print("node",i,"= ReLU(",nodes[i],")")
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump(dict(nodes=nodes,layers=layers,out=out,bounds=bounds),f)
