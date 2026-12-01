# WHY: Weight-only algebra (allowed): test whether B's layer-1 units are positive rescalings of A's layer-1 units (row of W1 and bias scaled by the same positive factor). If a full bijection exists, B is plausibly a rescaled/permuted copy of A (case E); if not, likely case D.
import numpy as np
z=np.load('/work/_public.npz')
A1=z['A_W1'];ab1=z['A_b1'];B1=z['B_W1'];bb1=z['B_b1']
def match(A,ab,B,bb):
    # for each B row find A row proportional with same scale applied to bias
    n=A.shape[0]
    usedA=set(); pairs=[]
    for j in range(n):
        rb=B[j]; bbias=bb[j]
        best=None
        for i in range(n):
            if i in usedA: continue
            ra=A[i]
            # find scale from first nonzero of rb
            nz=np.nonzero(rb)[0]
            if len(nz)==0:
                # zero row: bias must also be handled
                if np.all(ra==0) and ab[i]==0 and bbias==0:
                    best=(i,1.0); break
                continue
            k=nz[0]; s=rb[k]/ra[k] if ra[k]!=0 else None
            if s is None or not np.isfinite(s) or s<=0: continue
            if np.allclose(ra*s,rb,atol=1e-9,rtol=1e-12) and abs(ab[i]*s-bbias)<1e-9*max(1,abs(bbias)):
                best=(i,s); break
        if best is None:
            pairs.append((None,None))
        else:
            pairs.append(best); usedA.add(best[0])
    return pairs
p=match(A1,ab1,B1,bb1)
unmatched=[j for j,(i,s) in enumerate(p) if i is None]
print('layer1 unmatched B rows:',len(unmatched),unmatched[:20])
scales=[s for i,s in p if s is not None]
print('num matched',len(scales))
print('sample scales',sorted(set(np.round(scales,6)))[:20])
print('unmatched A rows count',256-len(usedA))
