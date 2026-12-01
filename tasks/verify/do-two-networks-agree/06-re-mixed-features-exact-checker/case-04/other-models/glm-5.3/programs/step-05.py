# WHY: Inspect the unmatched layer-1 rows: are they dead on the box (upper bound <=0), duplicates, or something else? Compute interval bounds b + sum|w| (upper) and b - sum|w| (lower) for every layer-1 unit of both nets.
import numpy as np
z=np.load('/work/_public.npz')
A1=z['A_W1'];ab1=z['A_b1'];B1=z['B_W1'];bb1=z['B_b1']
def bounds(M,b):
    s=np.abs(M).sum(axis=1)
    return b-s, b+s
loA,hiA=bounds(A1,ab1); loB,hiB=bounds(B1,bb1)
print('A dead (hi<=0):',np.sum(hiA<=0), 'A always active (lo>=0):',np.sum(loA>=0), 'A other:',np.sum((hiA>0)&(loA<0)))
print('B dead (hi<=0):',np.sum(hiB<=0), 'B always active (lo>=0):',np.sum(loB>=0), 'B other:',np.sum((hiB>0)&(loB<0)))
# redo matching properly and report unmatched rows with their bounds
def match(A,ab,B,bb):
    usedA=set(); pairs=[]; 
    key={}
    for i in range(A.shape[0]):
        r=A[i]; nz=np.nonzero(r)[0]
        if len(nz)==0:
            continue
        k=nz[0]
        # normalized row: divide by r[k]
        norm=np.round(r/r[k],12)
        key[(tuple(norm), np.round(ab[i]/r[k],12))]=i
    for j in range(B.shape[0]):
        rb=B[j]; nz=np.nonzero(rb)[0]
        found=None
        if len(nz)>0:
            k=nz[0]
            nr=np.round(rb/rb[k],12)
            i=key.get((tuple(nr),np.round(bb[j]/rb[k],12)))
            if i is not None and i not in usedA:
                s=rb[k]/A[i][k]
                if s>0: found=(i,s)
        pairs.append(found)
    return pairs
p=match(A1,ab1,B1,bb1)
unm=[j for j,q in enumerate(p) if q is None]
print('unmatched B rows:',len(unm))
for j in unm:
    print('B row',j,'lo',loB[j],'hi',hiB[j],'row nz',np.nonzero(B1[j])[0].size,'bias',bb1[j])
