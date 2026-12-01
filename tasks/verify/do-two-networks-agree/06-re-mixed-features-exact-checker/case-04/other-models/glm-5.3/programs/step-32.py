# WHY: Weight-only algebra (allowed): test the hypothesis that B(x) = A(Sx) for a signed
# permutation S of the inputs (possibly plus unit permutation and positive rescaling). If so,
# layer-1 rows of B must be positive rescalings of layer-1 rows of A with coordinates permuted
# and sign-flipped: the multiset of |entries| of the B row must equal scale * that of the A row.
import numpy as np
z=np.load('/work/_public.npz')
WA=np.array(z['A_W1'],float); bA=np.array(z['A_b1'],float)
WB=np.array(z['B_W1'],float); bB=np.array(z['B_b1'],float)

sA=np.abs(WA).sum(axis=1); loA=bA-sA; hiA=bA+sA
sB=np.abs(WB).sum(axis=1); loB=bB-sB; hiB=bB+sB
deadA=hiA<=0; deadB=hiB<=0

# candidate matching: for each pair (i,j) not dead, check if sorted |WB[j]| * c = sorted |WA[i]|
# for c = |WB[j,k]|/|WA[i,k]| at the position where they differ... simpler: compare multisets of
# ratios: multiset{|WB[j]|}/multiset{|WA[i]|} must be a constant.
def rowkey(w):
    return np.sort(np.abs(w))
matchedB={}
for j in range(256):
    if deadB[j]: continue
    bj=rowkey(WB[j])
    cands=[]
    for i in range(256):
        if deadA[i]: continue
        # scale candidates from bias ratio or from max entry
        bi=rowkey(WA[i])
        # try scale = bj_max/bi_max
        if bi[-1]==0: continue
        s=bj[-1]/bi[-1]
        if np.allclose(bi*s,bj,atol=1e-9*max(1,bj[-1])):
            # bias must satisfy bB[j] = s * bA[i]
            if abs(bB[j]-s*bA[i])<1e-9*max(1,abs(bB[j])):
                cands.append((i,s))
    matchedB[j]=cands
nm=[j for j,c in matchedB.items() if not c]
print('B rows with no signed-perm+scaled A counterpart:',len(nm),nm[:20])
multi=[(j,c) for j,c in matchedB.items() if len(c)>1]
print('B rows with multiple candidates:',len(multi))
# check the whole 256x256 with dead units handled separately
print('dead A',int(deadA.sum()),'dead B',int(deadB.sum()))
