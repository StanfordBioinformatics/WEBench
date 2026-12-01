# WHY: Obtain exact affine interval bounds and proportionality classes from weights.
import numpy as np
from collections import Counter, defaultdict
from functools import reduce
from math import gcd
d=np.load("/work/source_arrays.npz")
A=d["W1"]; b=d["b1"]; C=d["W2"]; c=d["b2"]; v=d["W3"][0]
lo=d["lo"]; hi=d["hi"]
lower=b+np.maximum(A,0)@lo+np.minimum(A,0)@hi
upper=b+np.maximum(A,0)@hi+np.minimum(A,0)@lo
dead=np.flatnonzero(upper<=0); live=np.flatnonzero(lower>=0)
mixed=np.flatnonzero((lower<0)&(upper>0))
print("First layer dead",len(dead),dead.tolist())
print("First layer always active",len(live),live.tolist())
print("First layer mixed",len(mixed),mixed.tolist())
print("bound ranges",np.quantile(lower,[0,.1,.5,.9,1]),np.quantile(upper,[0,.1,.5,.9,1]))
for name in ["W1","b1","W2","b2","W3"]:
    a=d[name]
    for n in range(40):
        if np.all(a*2**n == np.rint(a*2**n)):
            print(name,"denominator divides",2**n);break
def key_row(row):
    for n in range(40):
        if np.all(row*2**n==np.rint(row*2**n)):break
    z=np.rint(row*2**n).astype(np.int64)
    g=reduce(gcd, map(int,abs(z)),0)
    return tuple(z//g)
groups=defaultdict(list)
for i,row in enumerate(np.c_[A,b]):
    groups[key_row(row)].append(i)
print("positive proportional groups", [g for g in groups.values() if len(g)>1])
negpairs=[]
for k,g in groups.items():
    nk=tuple(-x for x in k)
    if nk in groups and k<nk:negpairs.append((g,groups[nk]))
print("opposite proportional groups",negpairs)
print("W3 values",Counter(v))
print("W2 column nonzero count range", np.quantile(np.count_nonzero(C,axis=0),[0,.1,.5,.9,1]))
print("W2 row nonzero count range", np.quantile(np.count_nonzero(C,axis=1),[0,.1,.5,.9,1]))
print("b2 quantiles",np.quantile(c,[0,.1,.5,.9,1]))
np.savez("/work/analysis1.npz",lower=lower,upper=upper,dead=dead,live=live,mixed=mixed)
