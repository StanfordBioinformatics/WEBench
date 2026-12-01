# WHY: Find exact affine-form equivalences and algebraic dependencies in the weight tensors.
import numpy as np, math
from collections import defaultdict
w=np.load("/work/weights.npz")
A=np.column_stack([w["W1"],w["b1"]])
def groups(M):
    z=defaultdict(list)
    for i,row in enumerate(M):
        den=max(float(v).as_integer_ratio()[1] for v in row)
        ints=[int(v*den) for v in row]
        g=math.gcd(*ints)
        if not g:
            z[tuple(ints)].append((i,0.))
        else:
            sign=next(v for v in ints if v)
            g=g if sign>0 else -g
            z[tuple(v//g for v in ints)].append((i,g/den))
    return list(z.values())
g=groups(A)
print("W1 affine groups:",len(g))
for v in g: print(v)
for name,M in [("W1+b",A),("W2+b",np.column_stack([w["W2"],w["b2"]])),("W2",w["W2"])]:
    s=np.linalg.svd(M,compute_uv=False)
    print(name,"rank",np.linalg.matrix_rank(M),"sv tail",s[-15:])
    gg=groups(M)
    print(name,"nontrivial row groups",[v for v in gg if len(v)>1])
print("W2 column groups",[v for v in groups(w["W2"].T) if len(v)>1])
for name in ["W1","b1","W2","b2","W3"]:
    a=w[name]
    print(name,"largest denominator",max(float(v).as_integer_ratio()[1] for v in a.flat))
np.savez("/work/affine_groups.npz", group=np.array([next(j for j,g1 in enumerate(g) if any(t[0]==i for t in g1)) for i in range(192)]),
         scale=np.array([next(t[1] for g1 in g for t in g1 if t[0]==i) for i in range(192)]))
