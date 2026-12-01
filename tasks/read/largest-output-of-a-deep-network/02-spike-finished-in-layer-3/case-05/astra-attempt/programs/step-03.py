# WHY: Derive a global symbolic representation from weights using exact ReLU identities,
# without computing activations or outputs at any particular input.
import numpy as np, pickle
from fractions import Fraction as F

D=np.load("/work/source_weights.npz")
# Keys -1, 0..11, and >=12 denote constant, inputs, and canonical ReLU symbols.
def add_scaled(dst, src, c):
    if not c: return
    for j,v in src.items():
        t=dst.get(j,F(0))+c*v
        if t: dst[j]=t
        elif j in dst: del dst[j]
def scaled(src,c):
    return {j:c*v for j,v in src.items() if c*v}
defs={}
cache={}
layers=[]
h=[{i:F(1)} for i in range(12)]
nextid=12
def canonical(p):
    # Prefer a variable rather than the constant for orientation.
    keys=sorted(p,key=lambda j:(j==-1,j))
    fac=p[keys[0]]
    q={j:v/fac for j,v in p.items()}
    return tuple(sorted(q.items())),q,fac
for k in range(1,7):
    mat=D[f"W{k}"]; bias=D[f"b{k}"]
    out=[]
    for r in range(64):
        p={-1:F(float(bias[r]))} if bias[r] else {}
        for j in np.flatnonzero(mat[r]):
            add_scaled(p,h[j],F(float(mat[r,j])))
        # Constants and nonnegative combinations of ReLU symbols need no new ReLU.
        if not p:
            z={}
        elif all((j==-1 or j>=12) and v>=0 for j,v in p.items()):
            z=p.copy()
        elif all((j==-1 or j>=12) and v<=0 for j,v in p.items()):
            z={}
        else:
            key,q,fac=canonical(p)
            if key not in cache:
                cache[key]=nextid
                defs[nextid]={"affine":q,"layer":k,"unit":r}
                nextid+=1
            rid=cache[key]
            if fac>0:
                z={rid:fac}
            else:
                z={rid:-fac}
                add_scaled(z,p,F(1))
        out.append(z)
    h=out; layers.append(h)
    print("Layer",k,"total symbolic ReLUs",len(defs),
          "max expression length",max(map(len,h)))
y={-1:F(float(D["b7"][0]))} if D["b7"][0] else {}
for j in np.flatnonzero(D["W7"][0]):
    add_scaled(y,h[j],F(float(D["W7"][0,j])))
needed=set(j for j in y if j>=12)
todo=list(needed)
while todo:
    j=todo.pop()
    for i in defs[j]["affine"]:
        if i>=12 and i not in needed:
            needed.add(i);todo.append(i)
print("Output symbolic expression:",y)
print("Number of relevant ReLUs:",len(needed))
for j in sorted(needed):
    print("R",j,"=",defs[j])
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump({"defs":defs,"layers":layers,"output":y,"needed":needed},f)
