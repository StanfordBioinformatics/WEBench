# WHY: Find exact affine-form equivalences and inspect weight-only ranks and cancellations.
import numpy as np, collections, math
D=np.load("/work/source_weights.npz")
A=np.c_[D["W1"],D["b1"]]
def canonical(row):
    # All values dyadic, find exact integer representation.
    nums=[float(t).as_integer_ratio() for t in row]
    den=max(d for n,d in nums)
    v=np.array([n*(den//d) for n,d in nums],dtype=np.int64)
    g=math.gcd(*v.tolist())
    v//=g
    p=np.flatnonzero(v)[0]
    sign=1 if v[p]>0 else -1
    return tuple(v*sign),sign*g/den
groups=collections.defaultdict(list)
for i,r in enumerate(A):
    key,scale=canonical(r)
    groups[key].append((i,scale))
print("first-layer unsigned groups",len(groups))
print("size counts",collections.Counter(map(len,groups.values())))
print("signed group count",sum(len(set(np.sign(s) for i,s in v)) for v in groups.values()))
for k,v in list(groups.items())[:12]:
    print("form",k,"members",v)
keys=list(groups)
G=np.array(keys,dtype=float)
P=np.zeros((768,2*len(keys)))
for g,key in enumerate(keys):
    for i,s in groups[key]:
        P[i,2*g+(s<0)]=abs(s)
C=D["W2"]@P
print("collapsed W2 shape",C.shape,"nnz",np.count_nonzero(C))
print("collapsed nnz rows",collections.Counter(np.count_nonzero(C,axis=1)))
print("rank W1 affine",np.linalg.matrix_rank(A))
print("rank W2",np.linalg.matrix_rank(D["W2"]))
print("rank collapsed",np.linalg.matrix_rank(C))
print("W1 units proportional outgoing columns",end=" ")
cg=collections.defaultdict(list)
for i in range(768):
    key,s=canonical(D["W2"][:,i]); cg[key].append((i,s))
print("groups",len(cg),"sizes",collections.Counter(map(len,cg.values())))
np.savez("/work/canonical1.npz",G=G,P=P,C=C)
