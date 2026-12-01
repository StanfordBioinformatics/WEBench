# WHY: Derive absolute-value decompositions algebraically from symbolic weight expressions.
import numpy as np, pickle
from fractions import Fraction

with open("/work/reduced.pkl","rb") as f:
    d=pickle.load(f)
nodes=d["nodes"]

def decompose(q, exclude=()):
    r=nodes[q]
    affine=np.array([r.get(j,0.) for j in range(13)])
    terms=[]
    other={}
    for j,a in r.items():
        if j<=12:
            continue
        if j in exclude:
            other[j]=a
            continue
        t=nodes[j]
        assert all(i<=12 for i in t),(q,j)
        v=np.array([t.get(i,0.) for i in range(13)])
        affine+=0.5*a*v
        terms.append((j,a/2))
    print("q",q,"affine residual:",affine)
    print("exact residual:",[str(Fraction(float(v))) for v in affine])
    print("abs coefficients:",terms,"other terms",other)
    return affine,terms,other

decompose(56)
decompose(85,exclude=(56,))
decompose(61)
decompose(82)
decompose(69,exclude=(56,))
print("q88 coefficients:",nodes[88])
