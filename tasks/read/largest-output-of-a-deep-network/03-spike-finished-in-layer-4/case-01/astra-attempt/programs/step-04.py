# WHY: Rebuild the exact global symbolic model, also removing ReLUs of nonnegative sums.
import numpy as np, math, pickle
from fractions import Fraction as F
D=np.load("/work/source_weights.npz")
nodes={}; canon_nodes={}; known_nonneg={}; origins={}
bounds={0:(F(1),F(1)),**{i:(F(-1),F(1)) for i in range(1,13)}}
layers=[[{j+1:F(1)} for j in range(12)]]

def addto(dst,src,c):
    if not c:return
    for i,v in src.items():
        t=dst.get(i,F(0))+c*v
        if t:dst[i]=t
        elif i in dst:del dst[i]
def canonical(e):
    if not e:return (),F(0)
    den=math.lcm(*(v.denominator for v in e.values()))
    ints={i:v.numerator*(den//v.denominator) for i,v in e.items()}
    g=math.gcd(*(abs(v) for v in ints.values()))
    if ints[min(ints)]<0:g=-g
    return tuple((i,v//g) for i,v in sorted(ints.items())),F(g,den)
def interval(e):
    lo=hi=F(0)
    for i,c in e.items():
        a,b=bounds[i]
        lo+=c*(a if c>=0 else b);hi+=c*(b if c>=0 else a)
    return lo,hi
def relu_expr(e,origin,positive_sum=False):
    if not e:return {}
    key,s=canonical(e)
    sg=1 if s>0 else -1
    signs=known_nonneg.get(key,set())
    if positive_sum or sg in signs:out=e.copy()
    elif -sg in signs:out={}
    else:
        lo,hi=interval(e)
        if lo>=0:out=e.copy()
        elif hi<=0:out={}
        else:
            if key not in canon_nodes:
                nid=13+len(nodes)
                canon_nodes[key]=(nid,sg)
                base={i:F(sg*v) for i,v in key}
                nodes[nid]=base
                origins[nid]=origin
                l,u=interval(base)
                bounds[nid]=(max(F(0),l),max(F(0),u))
            nid,ns=canon_nodes[key]
            factor=s*ns
            out={nid:abs(factor)}
            if factor<0:addto(out,e,F(1))
    if out:
        ko,so=canonical(out)
        known_nonneg.setdefault(ko,set()).add(1 if so>0 else -1)
    return out
for k in range(1,7):
    A=D[f"W{k}"];b=D[f"b{k}"];hs=[]
    before=len(nodes)
    for j,(row,bi) in enumerate(zip(A,b)):
        e={0:F(float(bi))} if bi else {}
        for v,h in zip(row,layers[-1]):
            if v:addto(e,h,F(float(v)))
        hs.append(relu_expr(e,(k,j),positive_sum=(k>1 and bi>=0 and np.all(row>=0))))
    layers.append(hs)
    print("layer",k,"new nodes",len(nodes)-before)
out={0:F(float(D["b7"][0]))}
for c,h in zip(D["W7"][0],layers[-1]):
    if c:addto(out,h,F(float(c)))
need=set(out);todo=list(out)
while todo:
    i=todo.pop()
    if i in nodes:
        for j in nodes[i]:
            if j not in need:need.add(j);todo.append(j)
active=sorted(need.intersection(nodes))
print("Output:",out)
print("Required nonlinear nodes:",len(active))
for i in active:
    n=nodes[i]
    print("node",i,"origin",origins[i],"constant",n.get(0,0),
          "nonlinear deps",[(j,v) for j,v in n.items() if j>12],
          "output coefficient",out.get(i,0))
pickle.dump(dict(nodes=nodes,layers=layers,out=out,bounds=bounds,origins=origins,active=active),
            open("/work/reduced.pkl","wb"))
