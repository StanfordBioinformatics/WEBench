# WHY: Perform exact rational symbolic simplification, with bounds over the entire box—not evaluations at points.
from pathlib import Path
code = r'''
from fractions import Fraction as F
import pickle
from collections import defaultdict

nodes = {}
bounds = {i:(F(-1),F(1)) for i in range(12)}
node_layers = {}
lookup = {}
next_id = 12

def add_scaled(dst, src, scale):
    if not scale:
        return
    for j,v in src.items():
        value = dst.get(j,F(0)) + scale*v
        if value:
            dst[j] = value
        elif j in dst:
            del dst[j]

def interval(expr):
    low=high=expr.get(-1,F(0))
    for j,c in expr.items():
        if j == -1:
            continue
        lo,hi=bounds[j]
        low += c*(lo if c>0 else hi)
        high += c*(hi if c>0 else lo)
    return low,high

def relu_symbolic(expr, layer):
    global next_id
    lo,hi = interval(expr)
    if lo>=0:
        return dict(expr)
    if hi<=0:
        return {}
    lead=min(j for j in expr if j!=-1)
    scale=expr[lead]
    q={j:v/scale for j,v in expr.items()}
    key=tuple(sorted(q.items()))
    if key not in lookup:
        n=next_id
        next_id+=1
        nodes[n]=q
        lookup[key]=n
        node_layers[n]=layer
        l,u=interval(q)
        bounds[n]=(max(F(0),l),max(F(0),u))
    n=lookup[key]
    result={n:abs(scale)}
    if scale<0:
        add_scaled(result,q,scale)
    return result

h=[{i:F(1)} for i in range(12)]
hidden=[]
for k in range(1,7):
    new=[]
    for row,b in zip(W[f"W{k}"],W[f"b{k}"]):
        expr={-1:F(float(b))} if b else {}
        for v,old in zip(row,h):
            if v:
                add_scaled(expr,old,F(float(v)))
        new.append(relu_symbolic(expr,k))
    h=new
    hidden.append(h)
    print("Layer",k,"total canonical ReLUs",len(nodes),
          "max symbolic terms",max(map(len,h)))

out={-1:F(float(W["b7"][0]))}
for v,old in zip(W["W7"][0],h):
    add_scaled(out,old,F(float(v)))

needed=set()
def visit(expr):
    for j in expr:
        if j>=12 and j not in needed:
            needed.add(j)
            visit(nodes[j])
visit(out)

def fmt(e):
    return " + ".join(f"({v})*"+("1" if j==-1 else f"x{j}" if j<12 else f"r{j}")
                      for j,v in sorted(e.items()))
print("OUTPUT:",fmt(out))
print("REACHABLE RELUS:",len(needed))
for j in sorted(needed):
    print(f"r{j}=relu({fmt(nodes[j])}) [layer {node_layers[j]}]")
pickle.dump(dict(nodes=nodes,bounds=bounds,layers=node_layers,out=out,
                 needed=needed,hidden=hidden),open("/work/symbolic.pkl","wb"))
'''
Path("/work/symbolic.py").write_text(code)
exec(compile(code,"/work/symbolic.py","exec"))
