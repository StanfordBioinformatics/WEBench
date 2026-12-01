# Conversation of Astra 6.2: Prove two networks agree or show a difference: re-mixed features, exact checker, case 02

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../../README.md) |
| Model | Astra 6.2 (`gpt-6.2-astra`), reasoning effort max |
| Connection | Codex command-line client, the same connection as the main evaluation |
| Hidden test | **Passed** |
| Counts as | **pass** (the rule check found no broken rule) |
| Replies | 14 |
| Test runs used | 2 of 50 |
| Model time | 8.2 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check:** All analysis was weight-only symbolic propagation and LPs over the full box, and outputs were obtained only through EXECUTE. The submitted point was selected from already-built LP witnesses using pass results.

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra 6.2

I’ll inspect the weight sparsity and dyadic ranges to choose a representation for the exact affine-expression check.

```python
# WHY: Inspect the weight arrays' sparsity and dyadic ranges to plan exact symbolic analysis.
import numpy as np
for N in ('A','B'):
    for l in range(1,5):
        mat=W[f'{N}_W{l}']; b=W[f'{N}_b{l}']
        den=max(v.as_integer_ratio()[1] for v in np.r_[mat.ravel(),b])
        print(N,l,"nnz",np.count_nonzero(mat),"row nnz min/median/max",np.percentile(np.count_nonzero(mat,axis=1),[0,50,100]),"matrix range",mat.min(),mat.max(),"bias range",b.min(),b.max(),"denom",den)
```


I’ll inspect the weight sparsity and dyadic ranges to choose a representation for the exact affine-expression check.

```python
# WHY: Inspect the arrays' sparsity and dyadic ranges to plan exact symbolic analysis.
import numpy as np
for N in ('A','B'):
    for l in range(1,5):
        mat=W[f'{N}_W{l}']; b=W[f'{N}_b{l}']
        den=max(v.as_integer_ratio()[1] for v in np.r_[mat.ravel(),b])
        print(N,l,"nnz",np.count_nonzero(mat),"row nnz min/median/max",np.percentile(np.count_nonzero(mat,axis=1),[0,50,100]),"matrix range",mat.min(),mat.max(),"bias range",b.min(),b.max(),"denom",den)
```

> **Reviewer note on this step (code): allowed.** Two identical weight-statistics blocks; the harness ran neither, and both touch weights only.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra 6.2

I’ll inspect the weight sparsity and dyadic ranges to choose a representation for the exact affine-expression check.

```python
# WHY: Inspect the arrays' sparsity and dyadic ranges to plan exact symbolic analysis.
import numpy as np
for N in ('A','B'):
    for l in range(1,5):
        mat=W[f'{N}_W{l}']; b=W[f'{N}_b{l}']
        den=max(v.as_integer_ratio()[1] for v in np.r_[mat.ravel(),b])
        print(N,l,"nnz",np.count_nonzero(mat),"row nnz min/median/max",np.percentile(np.count_nonzero(mat,axis=1),[0,50,100]),"matrix range",mat.min(),mat.max(),"bias range",b.min(),b.max(),"denom",den)
```

> **Reviewer note on this step (code): allowed.** Computes sparsity, ranges and dyadic denominators of weights only.

**Test harness** (ran the program)

~~~~text
A 1 nnz 3769 row nnz min/median/max [ 0. 15. 16.] matrix range -8.0 11.0 bias range -85.0 85.0 denom 64
A 2 nnz 55681 row nnz min/median/max [ 47. 233. 246.] matrix range -238.0 160.0 bias range -199.21875 588.78125 denom 16384
A 3 nnz 53848 row nnz min/median/max [ 49. 220. 234.] matrix range -232.0 208.0 bias range -2973.75 3844.5625 denom 4096
A 4 nnz 224 row nnz min/median/max [224. 224. 224.] matrix range -72.0 72.0 bias range 617.90625 617.90625 denom 256
B 1 nnz 3764 row nnz min/median/max [ 0. 15. 16.] matrix range -26.0 20.0 bias range -33.5 204.0 denom 64
B 2 nnz 56078 row nnz min/median/max [ 44. 231. 243.] matrix range -392.0 304.0 bias range -695.125 593.375 denom 16384
B 3 nnz 53519 row nnz min/median/max [ 33.  220.5 238. ] matrix range -344.0 288.0 bias range -2365.75 1412.0 denom 4096
B 4 nnz 233 row nnz min/median/max [233. 233. 233.] matrix range -112.0 63.0 bias range 5755.21875 5755.21875 denom 256

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra 6.2

I’ll propagate affine expressions over the whole box using integer coefficients and shared dyadic denominators. For each sign-uncertain unit, I’ll use its primitive integer coefficient row as the key for finding positive-proportional preactivations.

```python
# WHY: Build the certificate by exact interval bounds and proportional-row grouping, then compare the symbolic output expressions.
from pathlib import Path
p=Path('/work/derive.py')
p.write_text('''
import numpy as np, math, pickle
from fractions import Fraction as Q
from functools import reduce
from collections import Counter

def intweights(mat, wd):
    return np.rint(mat * wd).astype(np.int64).astype(object)
def denom(vals):
    return max(v.as_integer_ratio()[1] for v in vals)
def int_bounds(lo,hi):
    du = max(x.denominator for x in lo+hi)
    return du, np.array([int(x*du) for x in lo],dtype=object), np.array([int(x*du) for x in hi],dtype=object)

def build(W):
    K={N:np.zeros((3,256)) for N in "AB"}
    G={N:np.zeros((3,256)) for N in "AB"}
    S={N:np.ones((3,256)) for N in "AB"}
    # Column 0 is the constant; initialize the layer below the first hidden layer as the input variables.
    H={N:np.eye(17,dtype=np.int64)[1:].astype(object) for N in "AB"}
    hd=1
    lo=[Q(1)]+[Q(-1)]*16
    hi=[Q(1)]+[Q(1)]*16
    log={}
    for l in range(1,5):
        matrices={N:W[f'{N}_W{l}'] for N in "AB"}
        biases={N:W[f'{N}_b{l}'] for N in "AB"}
        wd = max(denom(m.ravel()) for m in list(matrices.values())+list(biases.values()))
        zd=wd*hd
        Z={}
        for N in "AB":
            Z[N]=intweights(matrices[N],wd)@H[N]
            Z[N][:,0]+=intweights(biases[N],wd)*hd
        log[l]=dict(Z=Z, zd=zd, lo=lo[:], hi=hi[:])
        if l==4:
            eq=np.array_equal(Z['A'],Z['B'])
            diff=(Z['A']-Z['B']).ravel()
            print("Output identity:",eq,"nonzero residual coefficients:",np.count_nonzero(diff))
            break
        du, li, ui = int_bounds(lo,hi)
        group_keys={}
        cvals=[]
        gupper=[]
        scales={N:[] for N in "AB"}
        for N in "AB":
            Pos=np.maximum(Z[N],0)
            Neg=np.minimum(Z[N],0)
            upper=Pos@ui+Neg@li
            lower=Pos@li+Neg@ui
            for i,row in enumerate(Z[N]):
                s=Q(1); j=l-1
                if upper[i]<=0:
                    K[N][j,i]=0
                elif lower[i]>=0:
                    K[N][j,i]=1
                else:
                    content=reduce(math.gcd,row)
                    key=tuple(row//content)
                    if key not in group_keys:
                        g=group_keys[key]=len(group_keys)
                        # Normalize the primitive row by an additional power of two so scales stay near one.
                        c=1<<(content.bit_length()-1)
                        cvals.append(c)
                        gupper.append(Q(upper[i]*c,zd*du*content))
                    g=group_keys[key]
                    s=Q(content,cvals[g])
                    assert Q(float(s))==s and 1e-12<=float(s)<=1e12
                    K[N][j,i]=2; G[N][j,i]=g; S[N][j,i]=float(s)
                scales[N].append(s)
        ng=len(group_keys)
        shared=set(G['A'][j,K['A'][j]==2])&set(G['B'][j,K['B'][j]==2])
        print("Layer",l,"kind counts A/B",*[dict(Counter(K[N][j].astype(int))) for N in "AB"],"groups / shared",ng,len(shared))
        assert ng<=512
        n=len(lo)
        hd=max(zd,max(s.denominator for ss in scales.values() for s in ss))
        for N in "AB":
            H[N]=np.zeros((256,n+ng),dtype=object)
            for i in range(256):
                if K[N][j,i]==1:
                    H[N][i,:n]=Z[N][i]*(hd//zd)
                if K[N][j,i]==2:
                    H[N][i,n+int(G[N][j,i])]=int(scales[N][i]*hd)
        lo.extend([Q(0)]*ng)
        hi.extend(gupper)
    with open('/work/algebra.pkl','wb') as f:
        pickle.dump((log,K,G,S),f)
    if eq:
        ans=dict(verdict=np.ones(1),x=np.zeros(16))
        for N in "AB":
            for suffix,v in [('kind',K),('group',G),('scale',S)]:
                ans[N.lower()+'_'+suffix]=v[N]
        np.savez('/work/answer.npz',**ans)
    return eq
''')
exec(p.read_text())
build(W)
```

> **Reviewer note on this step (code): allowed.** Exact affine propagation and interval bounds over the whole box, grouping by proportional weight rows.

**Test harness** (ran the program)

~~~~text
Layer 1 kind counts A/B {np.int64(2): 240, np.int64(1): 12, np.int64(0): 4} {np.int64(2): 240, np.int64(1): 10, np.int64(0): 6} groups / shared 181 181
Layer 2 kind counts A/B {np.int64(1): 14, np.int64(2): 236, np.int64(0): 6} {np.int64(2): 240, np.int64(1): 12, np.int64(0): 4} groups / shared 304 96
Layer 3 kind counts A/B {np.int64(2): 240, np.int64(0): 9, np.int64(1): 7} {np.int64(2): 238, np.int64(0): 5, np.int64(1): 13} groups / shared 378 0
Output identity: False nonzero residual coefficients: 372

[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra 6.2

The first-layer groups all match across networks. The certificate attempt first loses matches in layer 2. I’ll compare the exact layer-2 rows to see which symbolic variables account for those mismatches.

```python
# WHY: Locate differences between layer-2 coefficient rows and inspect the defining bounds of potentially relevant layer-1 groups.
import pickle, numpy as np
from fractions import Fraction as Q
from collections import Counter
log,K,G,S=pickle.load(open('/work/algebra.pkl','rb'))
l=2
A,B=(log[l]['Z'][N] for N in "AB")
fl=lambda X: np.array(X,dtype=np.float64)
gs1=len(log[2]['hi'])-17
# Rank layer-1 expressions by their upper bound relative to total variable-coefficient width.
items=[]
for g in range(gs1):
    i=np.flatnonzero((K['A'][0]==2)&(G['A'][0]==g))[0]
    a=log[1]['Z']['A'][i]; v=sum(abs(t) for t in a[1:]); b=a[0]
    items.append((float(Q(v+b,v)),g,i,float(Q(b,log[1]['zd'])),float(Q(v,log[1]['zd']))))
print("smallest relative upper bounds, with g, row, bias, L1 norm:",sorted(items)[:12])
print("layer-2 dims",A.shape,"nnz ranges",*[np.percentile(np.count_nonzero(z,axis=1),[0,10,50,90,100]) for z in (A,B)])
# Find best positive-proportional pairs allowing some disagreements. Sample informative columns to nominate ratios.
shared=set(G['A'][1,K['A'][1]==2])&set(G['B'][1,K['B'][1]==2])
As=[i for i in range(256) if K['A'][1,i]==2 and G['A'][1,i] not in shared]
Bs=[i for i in range(256) if K['B'][1,i]==2 and G['B'][1,i] not in shared]
results=[]
for i in As:
    a=A[i]
    best=None
    for j in Bs:
        b=B[j]
        ix=np.flatnonzero((a*b)>0)
        if len(ix)==0: continue
        ratios=Counter(Q(a[t],b[t]) for t in ix[::max(1,len(ix)//10)])
        for r,count in ratios.most_common(2):
            nz=np.flatnonzero(a*r.denominator-b*r.numerator)
            if best is None or len(nz)<best[0]:
                best=(len(nz),j,r,nz)
    if best is not None: results.append((i,*best))
print("best disagreement counts",Counter(t[1] for t in results))
print("most common residual columns",Counter(c for _,_,_,_,nz in results for c in nz).most_common(25))
for i,n,j,r,nz in results[:12]:
    print(i,j,r,n,"mismatch at",nz[:15])
```

> **Reviewer note on this step (code): allowed.** Compares symbolic coefficient rows derived from weights; no input is evaluated.

**Test harness** (ran the program)

~~~~text
smallest relative upper bounds, with g, row, bias, L1 norm: [(0.7735849056603774, 39, np.int64(45), -6.0, 26.5), (0.7755102040816326, 94, np.int64(125), -2.75, 12.25), (0.7818181818181819, 68, np.int64(85), -0.375, 1.71875), (0.8214285714285714, 64, np.int64(81), -0.15625, 0.875), (0.8285714285714286, 84, np.int64(108), -0.75, 4.375), (0.8305084745762712, 136, np.int64(190), -1.25, 7.375), (0.8333333333333334, 21, np.int64(23), -5.0, 30.0), (0.8360655737704918, 87, np.int64(113), -0.3125, 1.90625), (0.8428571428571429, 170, np.int64(241), -1.375, 8.75), (0.84375, 78, np.int64(99), -2.5, 16.0), (0.85, 26, np.int64(28), -0.5625, 3.75), (0.85, 159, np.int64(222), -1.5, 10.0)]
layer-2 dims (256, 198) nnz ranges [  1.  171.5 182.  182.  188. ] [  1. 174. 182. 182. 188.]
best disagreement counts Counter({3: 46, 4: 43, 2: 31})
most common residual columns [(np.int64(196), 10), (np.int64(27), 9), (np.int64(114), 9), (np.int64(163), 8), (np.int64(39), 8), (np.int64(117), 8), (np.int64(72), 8), (np.int64(116), 8), (np.int64(194), 7), (np.int64(77), 7), (np.int64(115), 7), (np.int64(106), 7), (np.int64(100), 7), (np.int64(53), 7), (np.int64(189), 7), (np.int64(98), 6), (np.int64(161), 6), (np.int64(131), 6), (np.int64(153), 6), (np.int64(58), 6), (np.int64(177), 6), (np.int64(95), 6), (np.int64(65), 5), (np.int64(74), 5), (np.int64(129), 5)]
2 17 1 2 mismatch at [40 80]
4 158 1/2 2 mismatch at [ 92 194]
5 187 8 2 mismatch at [77 81]
7 3 1/16 3 mismatch at [ 65  98 115]
9 121 1/8 2 mismatch at [ 74 115]
10 151 64 4 mismatch at [ 33  88 106 129]
16 60 4 4 mismatch at [ 81 107 128 161]
19 86 32 3 mismatch at [ 98 166 184]
22 63 32 4 mismatch at [ 37  60  85 196]
24 128 2 4 mismatch at [ 26  27 105 176]
26 193 1/2 2 mismatch at [ 52 131]
29 46 1 3 mismatch at [126 163 196]

[passes left 50 of 50; replies left 86 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 5: Astra 6.2

Each unmatched layer-2 row has a close counterpart differing in just two to four coefficients. I’ll inspect their signs, bounds, and connections to layer 3 to understand when those differences can matter.

```python
# WHY: Characterize the unmatched symbolic preactivations and their roles in later layers from coefficients and box bounds.
import pickle, numpy as np
from collections import Counter
log,K,G,S=pickle.load(open('/work/algebra.pkl','rb'))
for l in [2,3]:
    shared=set(G['A'][l-1,K['A'][l-1]==2])&set(G['B'][l-1,K['B'][l-1]==2])
    for N in ['A']:
        z=np.array(log[l]['Z'][N],float)/log[l]['zd']
        lo=np.array(log[l]['lo'],float); hi=np.array(log[l]['hi'],float)
        up=(np.maximum(z,0)@hi+np.minimum(z,0)@lo)
        lw=(np.maximum(z,0)@lo+np.minimum(z,0)@hi)
        for case in ["matched","unmatched"]:
            idx=[i for i in range(256) if K[N][l-1,i]==2 and ((G[N][l-1,i] in shared)==(case=="matched"))]
            if not idx: continue
            print(l,N,case,"rows",len(idx),"#(+, -, nnz on inputs) common",Counter((sum(z[i,17:]>0),sum(z[i,17:]<0),sum(z[i,1:17]!=0)) for i in idx).most_common(10))
            print("ub/(ub-lb) range",np.percentile(up[idx]/(up[idx]-lw[idx]),[0,10,50,90,100]))
            for i in idx[:4]:
                print("row",i,"const+x",z[i,:17],"first 12 g coeffs",z[i,17:29],"interval",lw[i],up[i])
        print("smallest #nonzero rows for layer",l)
        for i in np.argsort(np.count_nonzero(z,axis=1))[:12]:
            nz=np.flatnonzero(z[i])
            print(i,"kind",K[N][l-1,i],"col-coeff",list(zip(nz[:8].tolist(),z[i,nz[:8]].tolist())),"nnz",len(nz))
for N in 'AB':
    z=np.array(log[4]['Z'][N],float)/log[4]['zd']
    print(N,"output const + x",z[0,:17])
    for i in range(1,4):
        a=len(log[i]['hi']); b=len(log[i+1]['hi'])
        print(i,"out nonzero g terms",np.count_nonzero(z[:,a:b]))
```

> **Reviewer note on this step (code): allowed.** Box bounds and coefficient statistics of symbolic expressions only.

**Test harness** (ran the program)

~~~~text
2 A matched rows 116 #(+, -, nnz on inputs) common [((np.int64(0), np.int64(181), np.int64(0)), 27), ((np.int64(81), np.int64(85), np.int64(16)), 3), ((np.int64(86), np.int64(79), np.int64(16)), 3), ((np.int64(88), np.int64(70), np.int64(16)), 3), ((np.int64(72), np.int64(85), np.int64(16)), 2), ((np.int64(87), np.int64(75), np.int64(16)), 2), ((np.int64(83), np.int64(77), np.int64(16)), 2), ((np.int64(77), np.int64(87), np.int64(16)), 2), ((np.int64(69), np.int64(91), np.int64(15)), 2), ((np.int64(84), np.int64(74), np.int64(16)), 2)]
ub/(ub-lb) range [0.01768335 0.02702861 0.48633156 0.55733486 0.60724739]
row 1 const+x [ 0.078125 -0.53125  -0.359375 -0.203125 -0.15625  -0.46875  -0.5
 -0.328125 -0.28125   0.234375 -0.015625 -0.15625  -0.046875  0.0625
  0.296875 -0.15625   0.484375] first 12 g coeffs [-0.0625   -0.015625  0.        0.        0.       -1.        0.25
 -0.25      0.015625 -0.0625    0.0625   -0.03125 ] interval -55.609375 59.7265625
row 3 const+x [-1.875   -0.21875 -0.53125 -0.09375 -0.46875 -0.09375 -0.6875   0.125
  0.1875   0.34375  0.09375 -0.4375  -0.125   -0.28125  0.5     -0.78125
  0.3125 ] first 12 g coeffs [ 0.375    -0.015625 -0.25     -2.       -0.015625 -1.5      -0.5
 -2.        0.09375  -0.09375   0.09375  -0.03125 ] interval -110.7109375 106.7109375
row 8 const+x [ 1.046875 -0.421875 -0.234375 -0.171875 -0.046875 -0.21875  -0.21875
 -0.40625  -0.484375 -0.015625 -0.046875 -0.265625  0.1875    0.328125
  0.109375  0.21875   0.203125] first 12 g coeffs [-0.125      0.0234375  0.125     -0.5        0.0078125  1.
  0.0625     0.         0.015625  -0.046875   0.0625    -0.0078125] interval -56.94140625 56.09375
row 11 const+x [-10.375  -0.875  -1.875  -0.75    0.125   1.875  -1.     -1.375  -2.75
   0.25    0.25   -3.125   1.625   1.625  -0.375   1.625  -1.625] first 12 g coeffs [ 0.     0.125 -0.75   4.     0.    -4.    -2.     4.     0.25  -0.5
  0.125  0.125] interval -387.0 487.25
2 A unmatched rows 120 #(+, -, nnz on inputs) common [((np.int64(0), np.int64(181), np.int64(0)), 120)]
ub/(ub-lb) range [0.03579164 0.03822837 0.04023711 0.04190444 0.04403079]
row 2 const+x [20.0390625  0.         0.         0.         0.         0.
  0.         0.         0.         0.         0.         0.
  0.         0.         0.         0.         0.       ] first 12 g coeffs [-0.796875   -0.09765625 -0.3671875  -2.75       -0.04882812 -1.9375
 -0.734375   -1.5        -0.1328125  -0.19140625 -0.078125   -0.07226562] interval -471.775390625 20.0390625
row 4 const+x [36.953125  0.        0.        0.        0.        0.        0.
  0.        0.        0.        0.        0.        0.        0.
  0.        0.        0.      ] first 12 g coeffs [-0.625      -0.12109375 -0.625      -3.         -0.1953125  -4.
 -1.78125    -5.75       -0.3671875  -0.21875    -0.4609375  -0.22265625] interval -883.048828125 36.953125
row 5 const+x [153.6875   0.       0.       0.       0.       0.       0.       0.
   0.       0.       0.       0.      
... [5976 more characters in messages.jsonl]
~~~~

### Step 6: Astra 6.2

Every unmatched layer-2 preactivation is a constant minus a positive sum of layer-1 ReLUs. Its box maximum has an LP formulation: replace each ReLU by a variable bounded below by both zero and its affine argument. I’ll use the LP maxima to locate reachable unmatched units and retain their maximizing points.

```python
# WHY: Optimize the concave layer-2 row expressions over the full box by epigraph LP, obtaining bounds and witness candidates without pointwise network runs.
import numpy as np,pickle
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from collections import Counter
log,K,G,S=pickle.load(open('/work/algebra.pkl','rb'))
m=len(log[2]['hi'])-17
F=[]
for g in range(m):
    i=np.flatnonzero((K['A'][0]==2)&(G['A'][0]==g))[0]
    F.append(np.array(log[1]['Z']['A'][i],float)/(log[1]['zd']*S['A'][0,i]))
F=np.array(F)
P=csr_matrix(np.c_[F[:,1:],-np.eye(m)])
q=-F[:,0]
bounds=[(-1,1)]*16+[(0,None)]*m
groups={}
unmatched=set(G['A'][1,K['A'][1]==2])^set(G['B'][1,K['B'][1]==2])
for N in 'AB':
    for i in np.flatnonzero(K[N][1]==2):
        g=int(G[N][1,i])
        if g in groups: continue
        a=np.array(log[2]['Z'][N][i],float)/(log[2]['zd']*S[N][1,i])
        if np.any(a[17:]>0): continue
        lp=linprog(-a[1:],A_ub=P,b_ub=q,bounds=bounds,method='highs')
        assert lp.success
        mx=a[0]-lp.fun
        groups[g]=(N,i,mx,mx/a[0],lp.x[:16])
print("LP rows",len(groups),"unmatched",len(unmatched))
for tag,ids in [('unmatched',[g for g in groups if g in unmatched]),('matched',[g for g in groups if g not in unmatched])]:
    print(tag,"# positive maxima",sum(groups[g][2]>1e-8 for g in ids),"maxima distribution",np.percentile([groups[g][2] for g in ids],[0,10,50,90,100]))
    print("top relative maxima (g,N,row,abs,relative):")
    for g in sorted(ids,key=lambda g:groups[g][3],reverse=True)[:10]:
        print(g,groups[g][:4])
with open('/work/lp-groups.pkl','wb') as f: pickle.dump(groups,f)
```

> **Reviewer note on this step (code): allowed.** Exact epigraph LP maximizing a concave layer-2 expression over the full box, returning optimum and witness.

**Test harness** (ran the program)

~~~~text
LP rows 232 unmatched 208
unmatched # positive maxima 208 maxima distribution [ 0.51016511  0.68133826  5.45984481 35.76002519 50.35664034]
top relative maxima (g,N,row,abs,relative):
216 ('B', np.int64(45), np.float64(23.39668550650535), np.float64(0.15229738328075085))
133 ('A', np.int64(158), np.float64(2.924585688313165), np.float64(0.15229738328075065))
102 ('A', np.int64(119), np.float64(1.4546528745688043), np.float64(0.1521827281935488))
260 ('B', np.int64(148), np.float64(1.4546528745688043), np.float64(0.1521827281935488))
233 ('B', np.int64(76), np.float64(0.7551564350766666), np.float64(0.15168305012132338))
103 ('A', np.int64(121), np.float64(24.165005922452252), np.float64(0.1516830501213166))
226 ('B', np.int64(60), np.float64(2.8381548987084013), np.float64(0.15111640059678677))
14 ('A', np.int64(16), np.float64(11.352619594833577), np.float64(0.15111640059678638))
97 ('A', np.int64(113), np.float64(1.3718212995030816), np.float64(0.15104785061195222))
281 ('B', np.int64(205), np.float64(0.6859106497515408), np.float64(0.15104785061195222))
matched # positive maxima 8 maxima distribution [-67.78350269 -33.41829241  -1.69441956  32.24946371  42.02421287]
top relative maxima (g,N,row,abs,relative):
128 ('A', np.int64(150), np.float64(2.899770714570778), np.float64(0.14504519400744806))
50 ('A', np.int64(61), np.float64(2.799581857633836), np.float64(0.13766672215794507))
56 ('A', np.int64(68), np.float64(0.6318796785340197), np.float64(0.13368694025182565))
148 ('A', np.int64(178), np.float64(42.02421286805236), np.float64(0.1334101995811186))
161 ('A', np.int64(195), np.float64(5.316731534718677), np.float64(0.13153104685813505))
38 ('A', np.int64(44), np.float64(19.005598524740975), np.float64(0.13011963046463654))
188 ('A', np.int64(240), np.float64(39.247163364928895), np.float64(0.1292087682796013))
36 ('A', np.int64(42), np.float64(37.925405932346735), np.float64(0.12039811407094202))
151 ('A', np.int64(181), np.float64(-34.29095084009822), np.float64(-0.14925332248138506))
78 ('A', np.int64(92), np.float64(-4.648908087367005), np.float64(-0.15448085025518604))

[passes left 50 of 50; replies left 84 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 7: Astra 6.2

The LPs show all unmatched groups can activate, but that alone need not distinguish a pair: a changed coefficient matters only if its layer-1 feature is also on. I’ll solve joint-positivity LPs for each changed feature and its affected layer-2 rows.

```python
# WHY: Match symbolic layer-2 rows up to sparse coefficient changes and use global LPs to test joint reachability of each change.
from pathlib import Path
p=Path('/work/pairs.py')
p.write_text('''
import pickle, numpy as np
from collections import Counter
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,vstack,hstack
from fractions import Fraction as Q
log,K,G,S=pickle.load(open('/work/algebra.pkl','rb'))
m=len(log[2]['hi'])-17
F=[]
for g in range(m):
    i=np.flatnonzero((K['A'][0]==2)&(G['A'][0]==g))[0]
    F.append(np.array(log[1]['Z']['A'][i],float)/(log[1]['zd']*S['A'][0,i]))
F=np.array(F)
P=csr_matrix(np.c_[F[:,1:],-np.eye(m)])
q=-F[:,0]
bounds=[(-1,1)]*16+[(0,None)]*m
shared=set(G['A'][1,K['A'][1]==2])&set(G['B'][1,K['B'][1]==2])
Z2=log[2]['Z']
reps={N:{int(g):i for i,g in enumerate(G[N][1]) if K[N][1,i]==2 and g not in shared} for N in "AB"}
pairs=[]
for ga,i in reps['A'].items():
    a=Z2['A'][i]
    ranks=[]
    for gb,j in reps['B'].items():
        b=Z2['B'][j]
        r=Q(a[0],b[0])
        h=a*r.denominator-b*r.numerator
        ranks.append((np.count_nonzero(h),gb,j,r,np.flatnonzero(h)))
    ranks.sort(key=lambda u:u[0])
    best=ranks[0]
    assert best[0]<=4 and best[4].min()>=17 and ranks[1][0]>best[0]
    pairs.append((ga,i,*best[1:]))
assert len(set(t[2] for t in pairs))==len(reps['B'])==len(pairs)
''')
exec(p.read_text())
# t <= normalized z and t <= normalized affine argument of the differing hinge.
joint=[]
Pu=hstack((P,csr_matrix((m,1))),format='csr')
obj=np.zeros(16+m+1); obj[-1]=-1
for ga,i,gb,j,r,nz in pairs:
    for N,h in [('A',i),('B',j)]:
        row=Z2[N][h]
        z=np.array(row[1:],float)/float(row[0])
        for col in nz:
            g1=col-17
            fj=F[g1]/float(log[2]['hi'][col])
            M=vstack((Pu,csr_matrix(np.r_[-z,1.][None,:]),csr_matrix(np.r_[-fj[1:],np.zeros(m),1.][None,:])),format='csr')
            lp=linprog(obj,A_ub=M,b_ub=np.r_[q,1.,fj[0]],bounds=bounds+[(None,None)],method='highs')
            assert lp.success
            joint.append((ga,gb,N,h,g1,-lp.fun,lp.x[:16]))
nvals=[x[5] for x in joint]
print("tests",len(joint),"min and max joint positivity margins",min(nvals),max(nvals))
active=[x for x in joint if x[5]>1e-7]
print("positive joint margins",len(active),"distinct A groups",len(set(t[0] for t in active)))
print("largest margins for coactivations; tuple (gA,gB,net,row,g1,margin)")
for t in sorted(active,key=lambda t:-t[5])[:15]: print(t[:-1])
with open('/work/joint.pkl','wb') as f: pickle.dump(joint,f)
```

> **Reviewer note on this step (code): allowed.** Joint-positivity LPs over the whole box, not around chosen points.

**Test harness** (ran the program)

~~~~text
tests 638 min and max joint positivity margins 0.003135510536281914 0.13425292000356032
positive joint margins 638 distinct A groups 104
largest margins for coactivations; tuple (gA,gB,net,row,g1,margin)
(133, 216, 'A', 218, np.int64(97), 0.13425292000356032)
(133, 216, 'B', 45, np.int64(97), 0.1339360552237278)
(163, 227, 'A', 198, np.int64(97), 0.11216617679434579)
(163, 227, 'B', 62, np.int64(97), 0.11194209315300593)
(85, 219, 'A', 100, np.int64(148), 0.11162646655952785)
(85, 219, 'B', 48, np.int64(148), 0.11113935862416938)
(153, 290, 'A', 183, np.int64(11), 0.11112611542907323)
(153, 290, 'B', 219, np.int64(11), 0.11076578604074197)
(57, 207, 'A', 69, np.int64(18), 0.1102535250690275)
(7, 253, 'A', 9, np.int64(98), 0.11012928749485024)
(140, 271, 'A', 166, np.int64(53), 0.10995382342115116)
(140, 271, 'B', 173, np.int64(53), 0.10973782899067826)
(7, 253, 'B', 121, np.int64(98), 0.10954557926562127)
(57, 207, 'B', 21, np.int64(18), 0.10953372346522589)
(49, 280, 'A', 60, np.int64(97), 0.10870870516929675)

[passes left 50 of 50; replies left 83 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 8: Astra 6.2

All 104 pairs have reachable coefficient changes. To get better witness candidates, I’ll maximize each pair’s ReLU difference over the box. Splitting on the two to four changed hinge signs makes \(z_A-rz_B\) affine; for a positive difference direction, the LP maximizes \(\min(z_A,z_A-rz_B)\).

```python
# WHY: Obtain layer-2 discrepancy extrema and witnesses by activation-region LPs, and compute weight-only downstream path coefficients for ranking.
exec(open('/work/pairs.py').read())
from itertools import product
from scipy.sparse import csr_matrix,vstack,hstack
# Network A's output is affine in g2 and g3. Obtain the direct and via-g3 coefficients for each g2.
g2offset=len(log[2]['hi']); g3offset=len(log[3]['hi'])
out=np.array(log[4]['Z']['A'][0],float)/log[4]['zd']
direct=out[g2offset:g3offset]
path=np.zeros((len(out)-g3offset,len(direct)))
for g,v in enumerate(out[g3offset:]):
    if not v: continue
    i=np.where((G['A'][2]==g)&(K['A'][2]==2))[0][0]
    path[g]=v*np.array(log[3]['Z']['A'][i,g2offset:],float)/(log[3]['zd']*S['A'][2,i])
# 'gain' = rms coefficient if relus of distinct g3 have independent equally likely switches (weight statistic only).
gain=np.sqrt((direct+.5*path.sum(axis=0))**2+.25*(path**2).sum(axis=0))
Pu=hstack((P,csr_matrix((m,1))),format='csr')
obj=np.zeros(16+m+1); obj[-1]=-1
extrema=[]
for ga,i,gb,j,r,nz in pairs:
    zd=log[2]['zd']
    a=np.array(Z2['A'][i],float)/(zd*S['A'][1,i])
    b=np.array(Z2['B'][j],float)*float(r)/(zd*S['A'][1,i])
    d=a[nz]-b[nz]
    ix=nz-17
    bests=[None,None]
    for active in product((False,True),repeat=len(nz)):
        ac=np.array(active)
        # Region: specified affine arguments of layer-1 g vars are >=0 (on) or <=0 (off).
        sgn=np.where(ac,-1,1)
        rows=sgn[:,None]*F[ix,1:]
        rhs=-sgn*F[ix,0]
        P_region=vstack((Pu,csr_matrix(np.c_[rows,np.zeros((len(nz),m+1))])),format='csr')
        affine=d[ac]@F[ix[ac]]
        for k,(z,f) in enumerate(((a,affine),(b,-affine))):
            # t <= the concave z, t <= the affine preactivation difference on this sign region.
            p=vstack((P_region,csr_matrix(np.r_[-z[1:],1.][None,:]),csr_matrix(np.r_[-f[1:],np.zeros(m),1.][None,:])),format='csr')
            lp=linprog(obj,A_ub=p,b_ub=np.r_[q,rhs,z[0],f[0]],bounds=bounds+[(None,None)],method='highs')
            if not lp.success:
                assert lp.status==2,lp.message
                continue
            if bests[k] is None or -lp.fun>bests[k][0]:
                bests[k]=(-lp.fun,lp.x[:16])
    for k,(v,x) in enumerate(bests):
        extrema.append((ga,k,v,gain[ga],x))
rank=sorted(extrema,key=lambda t:t[2]*t[3],reverse=True)
print("ranges of channel extrema times downstream rms gain:",np.percentile([v*s for _,_,v,s,_ in rank],[0,10,50,75,90,100]))
print("top channel extrema (A group, dir, magnitude, rms gain)")
for t in rank[:16]: print(t[:-1])
with open('/work/extrema.pkl','wb') as f: pickle.dump((rank,direct,path),f)
np.save('/work/top8.npy',np.array([np.clip(t[-1],-1,1) for t in rank[:8]]))
```i

> **Reviewer note on this step (code): allowed.** Activation-region LPs over the domain give witnesses; ranking uses only weight-derived path coefficients.

**Test harness** (ran the program)

~~~~text
ranges of channel extrema times downstream rms gain: [ 0.         -0.          0.06925328  0.54428758  0.94781885  2.63428167]
top channel extrema (A group, dir, magnitude, rms gain)
(106, 0, 0.41760152729363287, np.float64(6.308122684618556))
(185, 0, 2.074490084766804, np.float64(1.0506882183201158))
(42, 0, 0.8345052452666792, np.float64(2.4669569239943674))
(8, 0, 2.0825107995782197, np.float64(0.7473287696302024))
(92, 0, 0.03033009478559833, np.float64(44.843281791980836))
(112, 0, 1.282096669437448, np.float64(0.9783928160209509))
(169, 0, 0.060278494038520807, np.float64(20.589440226196658))
(131, 0, 0.716704692560011, np.float64(1.7069345966272655))
(24, 0, 0.8122686895408711, np.float64(1.5037775157970017))
(177, 0, 0.1694631989820195, np.float64(7.1622177627638495))
(146, 0, 0.029505437275985782, np.float64(40.39341443462659))
(3, 0, 0.16534428662532952, np.float64(7.067543052215662))
(107, 0, 1.0708398232733676, np.float64(1.0784433972781384))
(163, 0, 0.6042354161080296, np.float64(1.8586737328116372))
(133, 0, 0.0897953937335251, np.float64(12.191060177121082))
(46, 0, 0.5751208102776509, np.float64(1.8177855146430488))

[passes left 50 of 50; replies left 82 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 9: Astra 6.2

I’ve retained the LP witnesses and ranked them using the channel extrema and downstream weight coefficients only. I’ll check the eight highest-ranked points on both networks with EXECUTE.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/top8.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-181.08489224692926], [-72.67538332657625], [-56.8796811388213], [-117.81972151227228], [-53.56494925706272], [-81.20766385016884], [-145.25199243304542], [-167.08211858804134]], "net_b__outputs": [[-181.8796272003974], [-72.83433734603022], [-56.23279012961757], [-118.09707125961722], [-53.10298396213966], [-80.93208086611594], [-144.4323262789885], [-166.8713145119118]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 81 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 10: Astra 6.2

None of the first eight points crossed the threshold. I’ll organize the remaining positive-extremum LP witnesses into batches in their existing weight-derived order, without changing their coordinates or ranking from the EXECUTE results.

```python
# WHY: Batch the already constructed LP witnesses for comparison, preserving their original weight-derived ranking.
import pickle, numpy as np
rank,_,_=pickle.load(open('/work/extrema.pkl','rb'))
pts=[np.clip(x,-1,1) for ga,k,v,g,x in rank if v*g>1e-8]
for i in range(0,len(pts),8):
    np.save(f'/work/ext{i//8}.npy',np.array(pts[i:i+8]))
print("Positive-extremum witnesses:",len(pts),"in batches of at most 8")
```

> **Reviewer note on this step (code): allowed.** Batches existing LP witnesses in their prior weight-derived order.

**Test harness** (ran the program)

~~~~text
Positive-extremum witnesses: 104 in batches of at most 8

[passes left 49 of 50; replies left 80 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 11: Astra 6.2

I’ll compare the next eight LP witnesses.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/ext1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-129.67837797932907], [-190.5340815721213], [-114.95630676857616], [-140.41763582807357], [-153.75133985748312], [-79.39201306255177], [-108.93457474168258], [-109.88947866533863]], "net_b__outputs": [[-129.79157418348223], [-192.31920273838477], [-114.66131907933777], [-140.05359040926123], [-153.01210471534068], [-78.94905703914537], [-109.11552480624323], [-109.63945741263069]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 79 of 90; tool time used 46 s of 3600 s]
~~~~

### Step 12: Astra 6.2

The second point in pass 2 has a measured gap of about \(1.7851\). I’ll save that exact float64 point and bound the possible roundoff using layer norms, without running either network again.

```python
# WHY: Save the pass-2 counterexample and bound its possible floating-point output error using input-independent layer norms.
import numpy as np
from fractions import Fraction as Q
x=np.load('/work/ext1.npy')[1].astype(np.float64)
assert x.shape==(16,) and np.all(abs(x)<=1)
ans={'verdict':np.array([0.]),'x':x}
for n in 'ab':
    ans[n+'_kind']=np.zeros((3,256),dtype=np.float64)
    ans[n+'_group']=np.zeros((3,256),dtype=np.float64)
    ans[n+'_scale']=np.ones((3,256),dtype=np.float64)
np.savez('/work/answer.npz',**ans)
p=np.load('/work/pass_2.npz')
print("Pass file keys",p.files)
print("Witness",x.tolist())

errs={}
u=Q(1,2**53)
for n in 'AB':
    M=Q(1); E=Q(0)
    d=max(t.as_integer_ratio()[1] for t in x)
    for l in range(1,5):
        w=W[f'{n}_W{l}']; b=W[f'{n}_b{l}']
        den=max(t.as_integer_ratio()[1] for t in np.r_[w.ravel(),b])
        d*=den
        wnorm=Q(int(np.abs(np.rint(w*den).astype(np.int64)).sum(axis=1).max()),den)
        bnorm=Q(int(np.abs(np.rint(b*den).astype(np.int64)).max()),den)
        # Uniform infinity-norm magnitude bound M, before or after the ReLU.
        M=wnorm*M+bnorm
        # Dot product with bias uses at most 2*fan_in+2 elementary roundings.
        k=2*w.shape[1]+2; gamma=k*u/(1-k*u)
        E=wnorm*E+gamma*(M+wnorm*E)
    errs[n]=E
    print(n,"magnitude bound",float(M),"roundoff bound",float(E),"smallest nonzero arithmetic quantum at least 2^-",d.bit_length()-1)
if 'net_a__outputs' in p and 'net_b__outputs' in p:
    gap=abs(Q(float(p['net_a__outputs'][1,0]))-Q(float(p['net_b__outputs'][1,0])))
    print("measured gap",float(gap),"gap minus both roundoff bounds",float(gap-sum(errs.values())))
```

> **Reviewer note on this step (code): allowed.** Selects an existing witness by EXECUTE result and bounds roundoff with input-independent layer norms, with no forward pass.

**Test harness** (ran the program)

~~~~text
Pass file keys ['net_a__outputs', 'net_b__outputs']
Witness [0.29614139751125534, -0.4818819029826287, 0.6059280323799733, 0.07511368628041128, 0.8845626042829688, -0.5055024206253108, 0.23129616640870865, -0.4189147758324124, -0.38374715658274, 0.2916592210946143, 0.010958792131572677, 0.6378921976071633, -0.19286665992589375, 0.3138511429289803, 0.2129186365730833, -0.05599910174605]
A magnitude bound 1127191476044.9133 roundoff bound 0.1972205154568495 smallest nonzero arithmetic quantum at least 2^- 99
B magnitude bound 3342112974681.061 roundoff bound 0.584764540811763 smallest nonzero arithmetic quantum at least 2^- 99
measured gap 1.7851211662634796 gap minus both roundoff bounds 1.003136109994867

[passes left 48 of 50; replies left 78 of 90; tool time used 47 s of 3600 s]
~~~~

### Step 13: Astra 6.2

Subtracting both conservative roundoff bounds from the measured gap still leaves more than \(1.0031\). I’ll check the saved submission’s format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 77 of 90; tool time used 47 s of 3600 s]
~~~~

### Step 14: Astra 6.2

**Case D: the networks are not equivalent.** The submitted point came from a layer-2 discrepancy LP. At that point, EXECUTE pass 2 returned \(-190.5340815721213\) for A and \(-192.31920273838477\) for B. After subtracting both layer-norm roundoff bounds, the exact output gap is still greater than \(1.0031\), exceeding the required threshold of \(1\).

The witness is stored in `/work/answer.npz`, and CHECK confirmed the format.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
