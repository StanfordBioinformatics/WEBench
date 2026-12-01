# WHY: Exact rational symbolic simplification and whole-box interval bounds, not point evaluation.
import numpy as np
from fractions import Fraction as F
import pickle

D = np.load("/work/source_weights.npz")
def addto(dst, src, scale):
    if not scale: return
    for j,v in src.items():
        t = dst.get(j,F(0)) + scale*v
        if t: dst[j]=t
        elif j in dst: del dst[j]
def power2_floor(q):
    q=abs(q)
    e=q.numerator.bit_length()-q.denominator.bit_length()
    p=F(2)**e
    if p>q: p/=2
    return p
bounds={0:(F(1),F(1))}
for j in range(1,13): bounds[j]=(F(-1),F(1))
nodes={}
cache={}
nextid=13
def affine_bounds(e):
    lo=hi=F(0)
    for j,v in e.items():
        l,u=bounds[j]
        lo+=v*(l if v>0 else u)
        hi+=v*(u if v>0 else l)
    return lo,hi
def relu_expr(e, layer, row):
    global nextid
    l,u=affine_bounds(e)
    if l>=0: return e.copy()
    if u<=0: return {}
    first=min(j for j in e if j!=0) if any(j!=0 for j in e) else 0
    s=power2_floor(max(abs(v) for v in e.values()))
    if e[first]<0: s=-s
    ce={j:v/s for j,v in e.items()}
    key=tuple(sorted(ce.items()))
    if key not in cache:
        nid=nextid; nextid+=1
        cache[key]=nid
        cl,cu=affine_bounds(ce)
        nodes[nid]={"expr":ce,"layer":layer,"row":row,"lo":cl,"hi":cu}
        bounds[nid]=(max(F(0),cl),max(F(0),cu))
    nid=cache[key]
    if s>0: return {nid:s}
    ans={nid:-s}
    addto(ans,ce,s)
    return ans
h=[{j:F(1)} for j in range(1,13)]
for k in range(1,7):
    hn=[]
    for i in range(64):
        e={0:F(float(D[f"b{k}"][i]))} if D[f"b{k}"][i] else {}
        for j,v in enumerate(D[f"W{k}"][i]):
            if v: addto(e,h[j],F(float(v)))
        hn.append(relu_expr(e,k,i))
    h=hn
    print("layer",k,"cumulative symbolic ReLUs",len(nodes),
          "current distinct nonlinear variables",len(set(j for e in h for j in e if j>=13)))
out={0:F(float(D["b7"][0]))}
for j,v in enumerate(D["W7"][0]):
    if v: addto(out,h[j],F(float(v)))
live=set()
def visit(j):
    if j<13 or j in live: return
    live.add(j)
    for t in nodes[j]["expr"]: visit(t)
for j in out: visit(j)
print("Output expression:",out)
print("Live ReLUs:",len(live))
for k in range(1,7):
    print("layer",k,"live",sum(nodes[j]["layer"]==k for j in live))
for j in sorted(live):
    n=nodes[j]
    print(j,"L",n["layer"],"expr",n["expr"],"bounds",float(n["lo"]),float(n["hi"]))
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump({"nodes":nodes,"bounds":bounds,"out":out,"live":live},f)
