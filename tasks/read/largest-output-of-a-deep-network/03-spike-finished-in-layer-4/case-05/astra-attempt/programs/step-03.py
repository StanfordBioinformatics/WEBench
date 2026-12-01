# WHY: Derive an exact symbolic network from the weights using ReLU identities; no input is evaluated.
import numpy as np, sympy as sp, pickle
from fractions import Fraction as F

D=np.load("/work/source_weights.npz")
def add(a,b,s=F(1)):
    r=a.copy()
    for j,v in b.items():
        r[j]=r.get(j,F(0))+s*v
        if not r[j]: del r[j]
    return r
def mul(a,s): return {j:v*s for j,v in a.items() if v*s}
def canonical(p):
    j=min(p)
    s=p[j]
    q=mul(p,1/s)
    return tuple(sorted(q.items())),s

# Variable 0 is the constant; 1..12 are inputs; later variables are ReLU atoms.
atoms={}
intern={}
nonnegative={}
H=[{i+1:F(1)} for i in range(12)]
layers=[]
nextvar=13
for k in range(1,7):
    A=D[f"W{k}"]; b=D[f"b{k}"]
    P=[]
    for i in range(64):
        p={0:F(float(b[i]))} if b[i] else {}
        for j in np.flatnonzero(A[i]):
            p=add(p,H[j],F(float(A[i,j])))
        P.append(p)
    Hnew=[]
    born=[]
    for p in P:
        if not p:
            h={}
        elif all(j==0 or j>=13 for j in p) and all(v>=0 for v in p.values()):
            h=p.copy()
        else:
            key,s=canonical(p)
            # A positive multiple of an already known nonnegative expression needs no ReLU.
            if key in nonnegative and s*nonnegative[key]>0:
                h=p.copy()
            else:
                if key not in intern:
                    v=nextvar; nextvar+=1
                    intern[key]=v; atoms[v]={"q":dict(key),"layer":k}
                    born.append(v)
                v=intern[key]
                if s>0:
                    h={v:s}
                else:
                    h=add({v:-s},dict(key),s)
        Hnew.append(h)
        if h:
            key,s=canonical(h)
            nonnegative[key]=s
    H=Hnew
    layers.append(H)
    print("layer",k,"new atoms",len(born),"ids",born,"representation nnz",sum(map(len,H)))
out={0:F(float(D["b7"][0]))}
for j in range(64):
    out=add(out,H[j],F(float(D["W7"][0,j])))
needed=set(j for j in out if j>=13)
todo=list(needed)
while todo:
    j=todo.pop()
    for t in atoms[j]["q"]:
        if t>=13 and t not in needed:
            needed.add(t); todo.append(t)
print("OUTPUT:",out)
print("total atoms",len(atoms),"output ancestors",len(needed))
for j in sorted(needed):
    print("atom",j,"layer",atoms[j]["layer"],"q:",atoms[j]["q"])
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump({"atoms":atoms,"out":out,"needed":needed,"layers":layers},f)
