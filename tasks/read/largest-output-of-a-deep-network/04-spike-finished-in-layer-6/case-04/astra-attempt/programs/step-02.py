# WHY: Symbolically simplify the network using exact rational ReLU identities and global box bounds.
import numpy as np, pickle, math
from fractions import Fraction as F
from functools import reduce

bounds={i:(F(-1),F(1)) for i in range(12)}
nodes={}
cache={}
known_nonnegative=set()

def addto(out, e, scale=F(1)):
    for j,v in e.items():
        nv=out.get(j,F(0))+scale*v
        if nv: out[j]=nv
        elif j in out: del out[j]
    return out

def linear(row, prev, b):
    out={-1:F(float(b))} if b else {}
    for a,e in zip(row,prev):
        if a: addto(out,e,F(float(a)))
    return out

def interval(e):
    lo=hi=e.get(-1,F(0))
    for j,a in e.items():
        if j==-1: continue
        l,u=bounds[j]
        lo+=a*(l if a>0 else u)
        hi+=a*(u if a>0 else l)
    return lo,hi

def canonical(e):
    den=math.lcm(*(v.denominator for v in e.values()))
    nums={j:int(v*den) for j,v in e.items()}
    g=reduce(math.gcd,(abs(v) for v in nums.values()))
    first=min(j for j in nums if j!=-1) if any(j!=-1 for j in nums) else -1
    sign=1 if nums[first]>0 else -1
    key=tuple(sorted((j,v//(sign*g)) for j,v in nums.items()))
    return key,F(sign*g,den)

def relu(e):
    if not e: return {}
    key,scale=canonical(e)
    signedkey=(key,1 if scale>0 else -1)
    if signedkey in known_nonnegative:
        return e
    l,u=interval(e)
    if l>=0:
        out=e
    elif u<=0:
        out={}
    else:
        if key not in cache:
            j=12+len(nodes)
            ce={i:F(v) for i,v in key}
            cl,cu=interval(ce)
            nodes[j]=ce
            bounds[j]=(max(F(0),cl),max(F(0),cu))
            cache[key]=j
        j=cache[key]
        out={j:abs(scale)}
        if scale<0: addto(out,e)
    if out:
        k,s=canonical(out)
        known_nonnegative.add((k,1 if s>0 else -1))
    return out

layers=[]
prev=[{i:F(1)} for i in range(12)]
for k in range(1,7):
    before=len(nodes)
    pre=[linear(r,prev,b) for r,b in zip(W[f"W{k}"],W[f"b{k}"])]
    prev=[relu(e) for e in pre]
    layers.append(prev)
    print("Layer",k,": added nodes",len(nodes)-before,"total",len(nodes),
          "expression lengths",sorted(map(len,prev)))
output=linear(W["W7"][0],prev,W["b7"][0])
needed=set()
def visit(e):
    for j in e:
        if j>=12 and j not in needed:
            needed.add(j); visit(nodes[j])
visit(output)
print("OUTPUT:",output)
print("Needed nonlinear nodes:",len(needed), sorted(needed))
for j in sorted(needed):
    print("r"+str(j),"= ReLU(",nodes[j],")")
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump(dict(nodes=nodes,bounds=bounds,layers=layers,output=output,needed=needed),f)
