# WHY: Weight-only algebra (allowed): determine whether a single global signed input
# permutation S (coordinates permuted, possibly sign-flipped) maps A's layer-1 rows onto B's
# (with positive row scaling). If yes, B(x)=A(Sx)+extra units, and I can then check whether A
# is invariant under S (case E) or not (case D candidate direction).
import numpy as np
z=np.load('/work/_public.npz')
WA=np.array(z['A_W1'],float); bA=np.array(z['A_b1'],float)
WB=np.array(z['B_W1'],float); bB=np.array(z['B_b1'],float)
sA=np.abs(WA).sum(axis=1); loA=bA-sA; hiA=bA+sA
sB=np.abs(WB).sum(axis=1); loB=bB-sB; hiB=bB+sB
deadA=hiA<=0; deadB=hiB<=0

# gather candidate (i,j,s) with value-multiset match, then derive coordinate maps
cand=[]
for j in range(256):
    if deadB[j]: continue
    bj=np.sort(np.abs(WB[j]))
    for i in range(256):
        if deadA[i]: continue
        bi=np.sort(np.abs(WA[i]))
        if bi[-1]==0: continue
        s=bj[-1]/bi[-1]
        if np.allclose(bi*s,bj,atol=1e-9*max(1,bj[-1])) and abs(bB[j]-s*bA[i])<1e-9*max(1,abs(bB[j])):
            cand.append((i,j,s))
print('candidate pairs',len(cand))
# derive coordinate assignment from pairs with many unique |values|
from collections import Counter
votes={}
for (i,j,s) in cand:
    for k in range(16):
        vb=abs(WB[j,k])
        if vb==0: continue
        ms=[m for m in range(16) if abs(abs(WA[i,m])*s-vb)<1e-9*max(1,vb)]
        if len(ms)==1:
            m=ms[0]
            sg=1.0 if (WB[j,k]>0)==(WA[i,m]*s>0) else -1.0
            votes.setdefault(k,Counter())[(m,sg)]+=1
for k in range(16):
    c=votes.get(k,Counter())
    print('B coord',k,'top votes',c.most_common(3))
