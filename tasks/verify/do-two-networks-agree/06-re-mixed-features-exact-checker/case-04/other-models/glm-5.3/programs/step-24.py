# WHY: Weight-only exact algebra (allowed): match layer-1 units of A to units of B by positive
# rescaling (exact Fractions, with multiplicity), list the unmatched units on both sides, and
# quantify how far each unmatched row is from its nearest counterpart. This identifies the
# perturbation structure and gives candidate directions for a counterexample point.
import numpy as np
from fractions import Fraction as F
z=np.load('/work/_public.npz')
WA=np.array(z['A_W1'],float); bA=np.array(z['A_b1'],float)
WB=np.array(z['B_W1'],float); bB=np.array(z['B_b1'],float)

def key_of(W,b,i):
    row=[F(float(v)) for v in W[i]]+[F(float(b[i]))]
    nz=[k for k,v in enumerate(row) if v!=0]
    if not nz: return ('zero',),F(1)
    k0=nz[0]; sc=abs(row[k0])
    return ('lin',tuple((k,row[k]/sc) for k in nz)), sc

cls={}
for i in range(256):
    k,s=key_of(WA,bA,i); cls.setdefault(k,{}).setdefault('A',[]).append((i,s))
for j in range(256):
    k,s=key_of(WB,bB,j); cls.setdefault(k,{}).setdefault('B',[]).append((j,s))

unmA=[];unmB=[]
for k,v in cls.items():
    la=v.get('A',[]); lb=v.get('B',[])
    n=min(len(la),len(lb))
    for t in range(n):
        pass
    if len(la)>len(lb):
        unmA += [la[t][0] for t in range(len(lb),len(la))]
    elif len(lb)>len(la):
        unmB += [lb[t][0] for t in range(len(la),len(lb))]
print('unmatched A units:',unmA)
print('unmatched B units:',unmB)

# interval bounds for these
def bh(W,b):
    s=np.abs(W).sum(axis=1); return b-s,b+s
loA,hiA=bh(WA,bA); loB,hiB=bh(WB,bB)
for i in unmA:
    print('A unit',i,'lo',loA[i],'hi',hiA[i],'nnz',np.count_nonzero(WA[i]))
for j in unmB:
    print('B unit',j,'lo',loB[j],'hi',hiB[j],'nnz',np.count_nonzero(WB[j]))

# downstream influence of unmatched A units: column of A_W2
A_W2=np.array(z['A_W2'],float); B_W2=np.array(z['B_W2'],float)
for i in unmA:
    col=A_W2[:,i]
    print('A unit',i,'W2 col norm',np.linalg.norm(col),'nnz',np.count_nonzero(col))
for j in unmB:
    col=B_W2[:,j]
    print('B unit',j,'W2 col norm',np.linalg.norm(col),'nnz',np.count_nonzero(col))
np.save('/work/unmA.npy',np.array(unmA)); np.save('/work/unmB.npy',np.array(unmB))
