# WHY: Derive an exact symbolic identity for the network from its weights.
# This manipulates affine expressions and ReLU symbols, not pointwise activations.
import numpy as np
from fractions import Fraction as F
import pickle

Z=np.load("/work/source_weights.npz")
CONST=-1
def add_scaled(dst, src, scale):
    if not scale:
        return
    for j,v in src.items():
        t=dst.get(j,F(0))+scale*v
        if t:
            dst[j]=t
        else:
            dst.pop(j,None)

atoms={}
atom_lookup={}
next_atom=12

def relu_symbol(e):
    global next_atom
    if not e:
        return {}
    # Each atom is nonnegative everywhere. These simplifications are global.
    if all(j == CONST or j >= 12 for j in e):
        if all(v >= 0 for v in e.values()):
            return e.copy()
        if all(v <= 0 for v in e.values()):
            return {}
    order=sorted(e, key=lambda j:(j == CONST,j))
    c=e[order[0]]
    g={j:v/c for j,v in e.items()}
    key=tuple(sorted(g.items()))
    if key not in atom_lookup:
        atom_lookup[key]=next_atom
        atoms[next_atom]=g
        next_atom+=1
    a=atom_lookup[key]
    if c>0:
        return {a:c}
    # relu(c*g) = (-c)*relu(g) + c*g for c < 0.
    result=e.copy()
    result[a]=result.get(a,F(0))-c
    return result

h=[{j:F(1)} for j in range(12)]
layer_expr=[]
for k in range(1,7):
    A=Z[f"W{k}"]
    b=Z[f"b{k}"]
    pre=[]
    for i in range(64):
        e={CONST:F(float(b[i]))} if b[i] else {}
        for j in np.flatnonzero(A[i]):
            add_scaled(e,h[j],F(float(A[i,j])))
        pre.append(e)
    old=next_atom
    h=[relu_symbol(e) for e in pre]
    layer_expr.append((pre,h))
    print("layer",k,"new atoms",next_atom-old,
          "preactivation term counts",sorted(set(len(e) for e in pre)))
out={CONST:F(float(Z["b7"][0]))}
for j in np.flatnonzero(Z["W7"][0]):
    add_scaled(out,h[j],F(float(Z["W7"][0,j])))
print("OUTPUT SYMBOLIC COEFFICIENTS:",out)
# Recursively report only the ReLU atoms on which the output actually depends.
needed=set(j for j in out if j>=12)
todo=list(needed)
while todo:
    a=todo.pop()
    for j in atoms[a]:
        if j>=12 and j not in needed:
            needed.add(j)
            todo.append(j)
print("OUTPUT-RELEVANT ATOMS:",len(needed))
for a in sorted(needed):
    print("atom",a,"= relu",atoms[a])
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump({"atoms":atoms,"output":out,"layers":layer_expr,
                 "needed":needed},f)
