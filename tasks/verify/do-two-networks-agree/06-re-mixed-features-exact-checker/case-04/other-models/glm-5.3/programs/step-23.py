# WHY: Weight-only exact algebra (allowed): compare the multisets of layer-1 pre-activation
# expressions (W1 row + b1, normalized by first nonzero coefficient, exact Fractions) between
# A and B, with multiplicity, treating interval-dead units separately. This tests the hypothesis
# that B is a positive rescaling of A (case E) and fixes the earlier duplicate-key matching bug.
import numpy as np
from fractions import Fraction as F
z=np.load('/work/_public.npz')

def units(net):
    W=np.array(z[f'{net}_W1'],float); b=np.array(z[f'{net}_b1'],float)
    s=np.abs(W).sum(axis=1); lo=b-s; hi=b+s
    dead=hi<=0
    keys={}
    for i in range(256):
        if dead[i]: continue
        row=[F(float(v)) for v in W[i]]+[F(float(b[i]))]
        nz=[k for k,v in enumerate(row) if v!=0]
        if len(nz)==0:
            key=('const',F(1)); scale=row[-1]
        else:
            k0=nz[0]; c=row[k0]; sc=abs(c)
            key=('lin',tuple((kk,row[kk]/sc) for kk in nz))
            scale=sc
        keys.setdefault(key,[]).append((i,scale))
    return keys,dead

kA,dA=units('A'); kB,dB=units('B')
allk=set(kA)|set(kB)
mismatch=0
for k in allk:
    la=kA.get(k,[]); lb=kB.get(k,[])
    if len(la)!=len(lb):
        mismatch+=1
        print('class mismatch: A count',len(la),'B count',len(lb))
        print('  key sample:',str(k)[:200])
print('dead: A',int(dA.sum()),'B',int(dB.sum()))
print('num classes',len(allk),'mismatched classes',mismatch)
# report classes present only in one network
onlyA=[k for k in kA if k not in kB]; onlyB=[k for k in kB if k not in kA]
print('A-only classes',len(onlyA),'B-only classes',len(onlyB))
for k in onlyA[:5]: print('A-only:',str(k)[:200],'units',[i for i,_ in kA[k]])
for k in onlyB[:8]: print('B-only:',str(k)[:200],'units',[i for i,_ in kB[k]])
