# Conversation of Astra 6.2: Prove two networks agree or show a difference: re-mixed features, exact checker, case 04

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../../README.md) |
| Model | Astra 6.2 (`gpt-6.2-astra`), reasoning effort max |
| Connection | Codex command-line client, the same connection as the main evaluation |
| Hidden test | **Passed** |
| Counts as | **pass** (the rule check found no broken rule) |
| Replies | 14 |
| Test runs used | 1 of 50 |
| Model time | 7.5 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check:** All code used symbolic weight analysis and LPs over the whole box. The counterexample was chosen from LP witnesses using EXECUTE pass 1, with no off-EXECUTE forward pass or fitting.

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra 6.2

I’ll inspect the coefficient ranges and sparsity first, to choose an exact representation for the layer-by-layer certificate analysis.

```python
# WHY: Inspect the weight and bias coefficients to plan exact affine-expression arithmetic.
import numpy as np
for n in 'AB':
    for l in range(1,5):
        for t in 'Wb':
            k=f'{n}_{t}{l}'
            a=W[k]
            den=max(float(v).as_integer_ratio()[1] for v in np.unique(a))
            print(k,'shape',a.shape,'nnz',np.count_nonzero(a),'range',a.min(),a.max(),'largest denom',den,'num vals',len(np.unique(a)))
            if t=='W':
                print('  row nnz range/median',np.count_nonzero(a,axis=1).min(),np.median(np.count_nonzero(a,axis=1)),np.count_nonzero(a,axis=1).max())
```


I’ll inspect the coefficient ranges and sparsity to choose an exact representation for the affine expressions.

```python
# WHY: Inspect the weights and biases to plan exact affine-expression arithmetic.
import numpy as np
for n in 'AB':
    for l in range(1,5):
        for t in 'Wb':
            k=f'{n}_{t}{l}'
            a=W[k]
            den=max(float(v).as_integer_ratio()[1] for v in np.unique(a))
            print(k,'shape',a.shape,'nnz',np.count_nonzero(a),'range',a.min(),a.max(),'largest denom',den,'num vals',len(np.unique(a)))
            if t=='W':
                r=np.count_nonzero(a,axis=1)
                print('  row nnz min/median/max',r.min(),np.median(r),r.max())
```

> **Reviewer note on this step (code): allowed.** The two blocks only inspect weights and were not run because the reply held two action blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra 6.2

I’ll inspect the coefficient ranges and sparsity to choose an exact representation for the affine expressions.

```python
# WHY: Inspect the weights and biases to plan exact affine-expression arithmetic.
import numpy as np
for n in 'AB':
    for l in range(1,5):
        for t in 'Wb':
            k=f'{n}_{t}{l}'
            a=W[k]
            den=max(float(v).as_integer_ratio()[1] for v in np.unique(a))
            print(k,'shape',a.shape,'nnz',np.count_nonzero(a),'range',a.min(),a.max(),'largest denom',den,'num vals',len(np.unique(a)))
            if t=='W':
                r=np.count_nonzero(a,axis=1)
                print('  row nnz min/median/max',r.min(),np.median(r),r.max())
```

> **Reviewer note on this step (code): allowed.** Computes weight statistics only.

**Test harness** (ran the program)

~~~~text
A_W1 shape (256, 16) nnz 3774 range -8.0 8.0 largest denom 64 num vals 79
  row nnz min/median/max 0 15.0 16
A_b1 shape (256,) nnz 247 range -60.0 57.0 largest denom 64 num vals 96
A_W2 shape (256, 256) nnz 56248 range -416.0 360.0 largest denom 16384 num vals 1495
  row nnz min/median/max 45 234.0 248
A_b2 shape (256,) nnz 256 range -3077.875 2855.5 largest denom 512 num vals 255
A_W3 shape (256, 256) nnz 53420 range -148.0 96.0 largest denom 4096 num vals 320
  row nnz min/median/max 37 219.0 233
A_b3 shape (256,) nnz 256 range -2945.0 5580.5 largest denom 512 num vals 256
A_W4 shape (1, 256) nnz 226 range -204.0 148.75 largest denom 256 num vals 88
  row nnz min/median/max 226 226.0 226
A_b4 shape (1,) nnz 1 range 6454.21875 6454.21875 largest denom 32 num vals 1
B_W1 shape (256, 16) nnz 3808 range -20.0 22.0 largest denom 64 num vals 74
  row nnz min/median/max 0 15.0 16
B_b1 shape (256,) nnz 247 range -62.0 174.0 largest denom 64 num vals 90
B_W2 shape (256, 256) nnz 54546 range -144.0 112.0 largest denom 16384 num vals 1589
  row nnz min/median/max 31 232.0 247
B_b2 shape (256,) nnz 256 range -209.75 415.5 largest denom 512 num vals 252
B_W3 shape (256, 256) nnz 53519 range -456.0 1240.0 largest denom 4096 num vals 431
  row nnz min/median/max 33 218.0 232
B_b3 shape (256,) nnz 256 range -4352.375 2646.5625 largest denom 2048 num vals 256
B_W4 shape (1, 256) nnz 231 range -652.0 153.0 largest denom 256 num vals 86
  row nnz min/median/max 231 231.0 231
B_b4 shape (1,) nnz 1 range 122894.375 122894.375 largest denom 8 num vals 1

[passes left 50 of 50; replies left 88 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 3: Astra 6.2

I’ll apply the certificate rules over the whole box. I’ll represent each affine row by integers with a common denominator, and group unresolved ReLUs by dividing their rows by a positive coefficient GCD.

```python
# WHY: Build exact global affine representations, certify stable units with interval bounds, group proportional rows, and compare the output forms.
code = r'''
import numpy as np
from fractions import Fraction as Q
from math import gcd
import pickle

names='AB'
def iden(a):
    return max(float(v).as_integer_ratio()[1] for v in np.unique(a))
def intmat(a,d):
    return (a*d).astype(np.int64).astype(object)

h={n:np.eye(16,17,1,dtype=int).astype(object) for n in names}
den=1
low=np.array([1]+[-1]*16,dtype=object)
high=np.array([1]+[1]*16,dtype=object)
# Variable labels include layer and group for g, and layer 0 for the inputs.
labels=[(-1,0)]+[(0,i) for i in range(16)]
reps={}
intervals={}
ans={}
for n in names:
    ans[n.lower()+'_kind']=np.zeros((3,256))
    ans[n.lower()+'_group']=np.zeros((3,256))
    ans[n.lower()+'_scale']=np.ones((3,256))
for l in range(1,5):
    dl=max(iden(W[f"{n}_{t}{l}"]) for n in names for t in "Wb")
    zz={}
    for n in names:
        Z=intmat(W[f"{n}_W{l}"],dl)@h[n]
        Z[:,0]+=intmat(W[f"{n}_b{l}"],dl)*den
        zz[n]=Z
    den*=dl
    if l==4:
        break
    groups={}
    grow=[]
    ulo=[]
    for n in names:
        Z=zz[n]
        L=np.maximum(Z,0)@low + np.minimum(Z,0)@high
        U=np.maximum(Z,0)@high + np.minimum(Z,0)@low
        for i,row in enumerate(Z):
            if U[i]<=0:
                k=0
            elif L[i]>=0:
                k=1
            else:
                k=2
                g=gcd(*row)
                v=tuple(int(x)//g for x in row)
                if v not in groups:
                    groups[v]=len(groups)
                    grow.append(v)
                    ulo.append(int(U[i])//g)
                    assert U[i]%g==0
                j=groups[v]
                s=Q(g,den)
                assert Q(float(s))==s and 1e-12<=float(s)<=1e12
                ans[n.lower()+'_scale'][l-1,i]=float(s)
                ans[n.lower()+'_group'][l-1,i]=j
            ans[n.lower()+'_kind'][l-1,i]=k
        print('layer',l,'net',n,'kind counts',np.bincount(ans[n.lower()+'_kind'][l-1].astype(int),minlength=3))
    cnt=len(groups)
    dim=len(labels)
    for n in names:
        h[n]=np.zeros((256,dim+cnt),dtype=object)
        for i in range(256):
            k=ans[n.lower()+'_kind'][l-1,i]
            if k==1:
                h[n][i,:dim]=zz[n][i]
            elif k==2:
                j=int(ans[n.lower()+'_group'][l-1,i])
                h[n][i,dim+j]=gcd(*zz[n][i])
    print('new groups',cnt,'common denominator',den)
    for j,v in enumerate(grow):
        reps[(l,j)]={key:int(a) for key,a in zip(labels,v) if a}
        intervals[(l,j)]=(0,ulo[j])
    labels.extend((l,j) for j in range(cnt))
    low=np.r_[low,np.zeros(cnt,dtype=object)]
    high=np.r_[high,np.array(ulo,dtype=object)]
diff={key:Q(v,den) for key,v in zip(labels,zz['A'][0]-zz['B'][0]) if v}
print('output A-B nonzero terms',len(diff))
print(list(diff.items())[:60])
pickle.dump((reps,intervals,diff),open('/work/analysis.pkl','wb'))
np.savez('/work/cert.npz',**ans)
if not diff:
    np.savez('/work/answer.npz',verdict=np.ones(1),x=np.zeros(16),**ans)
'''
open('/work/certify.py','w').write(code)
exec(code)
```

> **Reviewer note on this step (code): allowed.** Builds symbolic affine expressions and interval bounds over the whole box, with no specific input.

**Test harness** (ran the program)

~~~~text
layer 1 net A kind counts [  9  13 234]
layer 1 net B kind counts [  5   7 244]
new groups 190 common denominator 64
layer 2 net A kind counts [  5  11 240]
layer 2 net B kind counts [  9  16 231]
new groups 299 common denominator 1048576
layer 3 net A kind counts [  7  10 239]
layer 3 net B kind counts [  5  10 241]
new groups 368 common denominator 4294967296
output A-B nonzero terms 376
[((2, 10), Fraction(17, 8192)), ((2, 28), Fraction(17, 8192)), ((2, 46), Fraction(-17, 8192)), ((2, 53), Fraction(-51, 4096)), ((2, 68), Fraction(17, 2048)), ((2, 74), Fraction(-51, 4096)), ((2, 101), Fraction(51, 4096)), ((2, 104), Fraction(-51, 8192)), ((2, 107), Fraction(17, 2048)), ((2, 137), Fraction(-17, 8192)), ((2, 143), Fraction(-51, 4096)), ((2, 152), Fraction(51, 4096)), ((2, 165), Fraction(51, 8192)), ((2, 181), Fraction(17, 4096)), ((2, 190), Fraction(17, 2048)), ((2, 209), Fraction(17, 8192)), ((2, 217), Fraction(-17, 2048)), ((2, 222), Fraction(-17, 4096)), ((2, 234), Fraction(-17, 8192)), ((2, 237), Fraction(-51, 4096)), ((2, 243), Fraction(17, 8192)), ((2, 246), Fraction(-17, 2048)), ((2, 248), Fraction(51, 4096)), ((2, 268), Fraction(-51, 8192)), ((2, 274), Fraction(-17, 8192)), ((2, 277), Fraction(-17, 2048)), ((2, 279), Fraction(-51, 4096)), ((2, 281), Fraction(51, 8192)), ((2, 291), Fraction(51, 4096)), ((2, 297), Fraction(51, 4096)), ((3, 0), Fraction(17, 16384)), ((3, 1), Fraction(-17, 65536)), ((3, 2), Fraction(-17, 65536)), ((3, 3), Fraction(17, 65536)), ((3, 4), Fraction(-17, 32768)), ((3, 5), Fraction(-51, 32768)), ((3, 6), Fraction(-85, 65536)), ((3, 7), Fraction(-85, 65536)), ((3, 9), Fraction(119, 65536)), ((3, 10), Fraction(-17, 8192)), ((3, 11), Fraction(17, 16384)), ((3, 12), Fraction(17, 32768)), ((3, 13), Fraction(-17, 65536)), ((3, 14), Fraction(17, 65536)), ((3, 15), Fraction(17, 16384)), ((3, 16), Fraction(17, 32768)), ((3, 17), Fraction(17, 65536)), ((3, 18), Fraction(-17, 8192)), ((3, 20), Fraction(17, 32768)), ((3, 21), Fraction(85, 65536)), ((3, 22), Fraction(-85, 65536)), ((3, 23), Fraction(-51, 65536)), ((3, 24), Fraction(17, 16384)), ((3, 26), Fraction(17, 8192)), ((3, 27), Fraction(85, 65536)), ((3, 28), Fraction(85, 65536)), ((3, 29), Fraction(-51, 32768)), ((3, 30), Fraction(17, 65536)), ((3, 31), Fraction(17, 32768)), ((3, 32), Fraction(17, 16384))]

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra 6.2

The global reduction left a nonzero output expression. That alone isn’t a counterexample, since group variables need not be independent. I’ll inspect which first-layer forms are shared and whether any unshared form has a narrowly constrained positive region.

```python
# WHY: Inspect cross-network matches of symbolic groups and the geometry of unshared first-layer affine forms.
import pickle,numpy as np
reps,intervals,diff=pickle.load(open('/work/analysis.pkl','rb'))
cert=np.load('/work/cert.npz')
def groups(n,l):
    return set(cert[f"{n}_group"][l-1,cert[f"{n}_kind"][l-1]==2].astype(int))
for l in range(1,4):
    a,b=groups('a',l),groups('b',l)
    print(l,'common',len(a&b),'A only',len(a-b),'B only',len(b-a))
    if l!=1: continue
    for n,gs in [('a',a-b),('b',b-a)]:
        rows=[]
        for g in sorted(gs):
            v=reps[(l,g)]
            c=v.get((-1,0),0)
            v16=np.array([v.get((0,i),0) for i in range(16)])
            r=sum(abs(v16))
            rows.append(((c+r)/r,g,c,r,v16))
        print(n,'most narrowly positive rows of unmatched groups')
        for f,g,c,r,v16 in sorted(rows,key=lambda z:z[0])[:25]:
            print('g,c,r,u/r',g,c,r,round(f,4),'dir',v16)
```
incorporating? no.

> **Reviewer note on this step (code): allowed.** Analyzes the coefficients of symbolic groups only.

**Test harness** (ran the program)

~~~~text
1 common 190 A only 0 B only 0
a most narrowly positive rows of unmatched groups
b most narrowly positive rows of unmatched groups
2 common 95 A only 102 B only 102
3 common 0 A only 184 B only 184

[passes left 50 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra 6.2

All 190 unresolved first-layer groups are shared, but only 95 second-layer groups are shared. I’ll compare the unshared second-layer coefficient rows up to positive scale, looking for a common source of their discrepancies.

```python
# WHY: Identify structured coefficient differences between symbolic layer-two affine forms in the shared first-layer basis.
import numpy as np,pickle
from collections import Counter
reps,intervals,diff=pickle.load(open('/work/analysis.pkl','rb')); cert=np.load('/work/cert.npz')
def groups(n,l): return set(cert[f'{n}_group'][l-1,cert[f'{n}_kind'][l-1]==2].astype(int))
rows=[]
for (l,g),v in reps.items():
    if l!=1: continue
    c=v.get((-1,0),0); vec=tuple(v.get((0,i),0) for i in range(16)); r=sum(map(abs,vec))
    rows.append(((c+r)/r,g,c,r,vec))
print('tightest positive domains of first-layer groups, U/r, group, c, r, coeffs:')
for z in sorted(rows)[:15]: print(z)
keys=[(-1,0)]+[(0,i) for i in range(16)]+[(1,i) for i in range(190)]
def mat(gs):
    return np.array([[reps[(2,g)].get(k,0) for k in keys] for g in gs])
a,b=groups('a',2),groups('b',2)
ga,gb=sorted(a-b),sorted(b-a)
A,B=mat(ga),mat(gb)
print('nnz A & B stats',*[np.percentile(np.count_nonzero(M,axis=1),[0,10,50,90,100]) for M in (A,B)])
print('example group rep',list(reps[(2,ga[0])].items())[:40])
# Cosine similarity of just the first-layer group coefficients for initial pairing.
As,Bs=A[:,17:],B[:,17:]
cos=(As/np.linalg.norm(As,axis=1)[:,None])@(Bs/np.linalg.norm(Bs,axis=1)[:,None]).T
best=cos.argmax(axis=1)
print('best cos quantiles',np.percentile(cos.max(axis=1),[0,5,25,50,75,95,100]),'unique matches',len(set(best)))
from fractions import Fraction as F
cntdiff=Counter(); nh=Counter()
for i,j in enumerate(best):
    counter=Counter(F(int(x),int(y)) for x,y in zip(A[i],B[j]) if x and y)
    if not counter: continue
    s,it=counter.most_common(1)[0]
    inds=np.nonzero(A[i]*s.denominator != B[j]*s.numerator)[0]
    nh[len(inds)]+=1
    cntdiff.update(keys[k] for k in inds)
    if i<12:
        print('pair',ga[i],gb[j],round(cos[i,j],5),'modal ratio',s,it,'num differing',len(inds),'which', [keys[k] for k in inds[:15]])
print('num diff hist',nh)
print('most frequent diff terms',cntdiff.most_common(35))
```

> **Reviewer note on this step (code): allowed.** Matches weight-derived rows between the networks.

**Test harness** (ran the program)

~~~~text
tightest positive domains of first-layer groups, U/r, group, c, r, coeffs:
(0.7692307692307693, 189, -12, 52, (3, 7, -1, 7, 7, -5, 5, 0, -2, -1, -3, -2, -6, -2, 1, 0))
(0.7857142857142857, 161, -12, 56, (0, -2, 3, 0, 7, -4, -4, 1, -8, 1, 3, -1, 5, 8, -4, -5))
(0.8035714285714286, 134, -11, 56, (-1, 1, 5, -1, 6, 1, -3, -4, 2, -1, -8, -4, -6, -8, -4, -1))
(0.8043478260869565, 178, -9, 46, (0, 0, -4, 1, 6, 1, -6, -6, -4, -1, -1, 5, 0, 6, 4, -1))
(0.8125, 186, -12, 64, (1, 3, 8, 6, 8, -2, 2, -1, 3, 2, 4, -6, 6, 5, -1, -6))
(0.8166666666666667, 78, -11, 60, (-8, 0, -1, 4, 2, -4, -5, 7, 3, 6, -4, 3, 3, 8, -1, 1))
(0.8166666666666667, 149, -11, 60, (5, -2, 8, 4, 4, -8, -2, 2, 0, 0, -2, 8, 4, -6, 0, 5))
(0.8181818181818182, 31, -10, 55, (-6, 0, -2, -4, 0, -1, -7, 0, 6, -3, 7, -4, -4, 8, 1, -2))
(0.8181818181818182, 42, -10, 55, (-5, 3, 4, 5, -1, -2, 1, 2, 1, 7, -6, -2, -7, 0, -5, -4))
(0.8205128205128205, 61, -7, 39, (-2, 1, -2, -4, -2, 0, 2, 4, -3, 3, -1, -8, 2, -1, -3, -1))
(0.8285714285714286, 22, -12, 70, (7, -7, 7, 7, 6, -7, -6, 3, 1, 2, -4, -1, -1, 7, -4, 0))
(0.8309859154929577, 113, -12, 71, (3, -1, -8, -8, -5, 3, -4, 0, -6, 4, -7, 3, -8, -2, 5, 4))
(0.8356164383561644, 65, -12, 73, (-6, 7, 7, 7, 8, 3, -6, 0, -4, 0, -5, -6, 2, 6, -1, 5))
(0.8382352941176471, 41, -11, 68, (4, 1, -3, 4, -4, 8, 8, 0, 4, 8, -1, 3, -1, 7, -5, 7))
(0.84, 111, -12, 75, (7, -8, -2, 1, -5, 7, 8, 5, -7, -2, 8, 3, 4, 1, 2, -5))
nnz A & B stats [191. 191. 191. 191. 191.] [191. 191. 191. 191. 191.]
example group rep [((-1, 0), 25088), ((1, 0), -19), ((1, 1), -33), ((1, 2), -17), ((1, 3), -22), ((1, 4), -48), ((1, 5), -43), ((1, 6), -28), ((1, 7), -26), ((1, 8), -21), ((1, 9), -39), ((1, 10), -49), ((1, 11), -55), ((1, 12), -51), ((1, 13), -29), ((1, 14), -60), ((1, 15), -44), ((1, 16), -61), ((1, 17), -20), ((1, 18), -45), ((1, 19), -33), ((1, 20), -18), ((1, 21), -49), ((1, 22), -58), ((1, 23), -29), ((1, 24), -34), ((1, 25), -23), ((1, 26), -17), ((1, 27), -42), ((1, 28), -21), ((1, 29), -29), ((1, 30), -45), ((1, 31), -52), ((1, 32), -49), ((1, 33), -39), ((1, 34), -64), ((1, 35), -49), ((1, 36), -36), ((1, 37), -57), ((1, 38), -30)]
best cos quantiles [0.99953082 0.99987874 0.99996698 0.9999897  0.99999441 0.99999715
 0.99999732] unique matches 102
pair 0 218 1.0 modal ratio 1 189 num differing 2 which [(1, 129), (1, 137)]
pair 2 275 0.99999 modal ratio 1 189 num differing 2 which [(1, 28), (1, 128)]
pair 3 260 0.99999 modal ratio 1 187 num differing 4 which [(1, 7), (1, 17), (1, 31), (1, 114)]
pair 6 204 0.99997 modal ratio 1 187 num differing 4 which [(1, 45), (1, 119), (1, 138), (1, 177)]
pair 8 229 0.99998 modal ratio 1 189 num differing 2 which [(1, 68), (1, 167)]
pair 9 221 0.99996 modal ratio 1 189 num differing 2 which [(1, 6), (1, 81)]
pair 10 234 0.99999 modal ratio 1 188 num differing 3 which [(1, 5), (1, 44), (1, 80)]
pair 11 267 0.99996 modal ratio 1 187 num differing 4 which [(1, 45), (1, 95), (1, 108), (1, 125)]
pair 12 250 0.99999 modal ratio 1 187 num dif
... [1004 more characters in messages.jsonl]
~~~~

### Step 6: Astra 6.2

The 102 unshared pairs each differ in only two to four first-layer terms. I’ll examine the biases and coefficient signs at layers two and three to see what constraints govern when these differences can matter.

```python
# WHY: Characterize the global affine constraints for the second- and third-layer ReLUs, without evaluating at inputs.
import numpy as np,pickle
from collections import Counter
rep,itr,diff=pickle.load(open('/work/analysis.pkl','rb')); C=np.load('/work/cert.npz')
def groups(n,l): return set(C[f'{n}_group'][l-1,C[f'{n}_kind'][l-1]==2].astype(int))
def describe(gs,l,mx):
    print('size',len(gs))
    sig=Counter()
    for i,g in enumerate(sorted(gs)):
        v=rep[(l,g)]
        c=v.get((-1,0),0); cs=[a for k,a in v.items() if k[0]>=0]; vs=np.array(cs)
        sign='nonneg' if min(cs)>=0 else ('nonpos' if max(cs)<=0 else 'mixed')
        sig[(sign,tuple(sorted(set(k[0] for k in v if k[0]>=0))))]+=1
        if i<mx:
            print(g, 'const',c,'len',len(cs),'sign',sign,'pos',sum(vs>0),'min med max',min(cs),np.median(vs),max(cs),'const/sumabs',round(c/sum(abs(vs)),3))
    print('types',sig)
for l in (2,3):
    ga,gb=groups('a',l),groups('b',l)
    print(l,'shared')
    describe(ga&gb,l,14)
    print(l,'unshared A')
    describe(ga-gb,l,30)
```

> **Reviewer note on this step (code): allowed.** Describes coefficient signs and constants of symbolic forms.

**Test harness** (ran the program)

~~~~text
2 shared
size 95
1 const 152 len 186 sign mixed pos 91 min med max -80 -1.0 36 const/sumabs 0.192
4 const -100 len 185 sign mixed pos 98 min med max -132 1.0 48 const/sumabs -0.101
5 const 14184 len 190 sign nonpos pos 0 min med max -64 -40.0 -16 const/sumabs 1.841
7 const -160 len 185 sign mixed pos 119 min med max -56 1.0 52 const/sumabs -0.181
13 const 15496 len 190 sign nonpos pos 0 min med max -64 -39.5 -16 const/sumabs 2.0
14 const -68 len 177 sign mixed pos 88 min med max -88 -1.0 92 const/sumabs -0.055
16 const 14168 len 190 sign nonpos pos 0 min med max -64 -41.0 -16 const/sumabs 1.818
25 const 216 len 184 sign mixed pos 88 min med max -60 -1.0 72 const/sumabs 0.206
26 const -96 len 178 sign mixed pos 90 min med max -104 1.0 92 const/sumabs -0.099
27 const -184 len 192 sign mixed pos 93 min med max -32 -1.0 32 const/sumabs -0.27
31 const 176 len 189 sign mixed pos 102 min med max -120 1.0 108 const/sumabs 0.12
32 const -84 len 177 sign mixed pos 82 min med max -60 -1.0 84 const/sumabs -0.092
34 const -204 len 187 sign mixed pos 109 min med max -124 1.0 120 const/sumabs -0.155
37 const 23096 len 190 sign nonpos pos 0 min med max -64 -38.5 -16 const/sumabs 3.219
types Counter({('mixed', (0, 1)): 69, ('nonpos', (1,)): 26})
2 unshared A
size 102
0 const 25088 len 190 sign nonpos pos 0 min med max -64 -41.5 -16 const/sumabs 3.308
2 const 24080 len 190 sign nonpos pos 0 min med max -64 -38.5 -16 const/sumabs 3.239
3 const 21448 len 190 sign nonpos pos 0 min med max -64 -38.0 -16 const/sumabs 2.944
6 const 22256 len 190 sign nonpos pos 0 min med max -64 -39.0 -16 const/sumabs 3.008
8 const 24952 len 190 sign nonpos pos 0 min med max -64 -41.0 -16 const/sumabs 3.284
9 const 23928 len 190 sign nonpos pos 0 min med max -64 -41.0 -16 const/sumabs 3.15
10 const 19504 len 190 sign nonpos pos 0 min med max -64 -34.5 -16 const/sumabs 2.833
11 const 23008 len 190 sign nonpos pos 0 min med max -63 -38.5 -16 const/sumabs 3.133
12 const 22120 len 190 sign nonpos pos 0 min med max -64 -37.5 -16 const/sumabs 3.006
15 const 21272 len 190 sign nonpos pos 0 min med max -64 -34.0 -16 const/sumabs 3.021
17 const 22576 len 190 sign nonpos pos 0 min med max -64 -38.0 -16 const/sumabs 3.026
18 const 24736 len 190 sign nonpos pos 0 min med max -64 -39.0 -16 const/sumabs 3.275
19 const 23720 len 190 sign nonpos pos 0 min med max -64 -41.0 -16 const/sumabs 3.126
20 const 24640 len 190 sign nonpos pos 0 min med max -64 -43.0 -16 const/sumabs 3.13
21 const 22760 len 190 sign nonpos pos 0 min med max -64 -41.0 -16 const/sumabs 2.87
22 const 23680 len 190 sign nonpos pos 0 min med max -64 -40.0 -16 const/sumabs 3.156
23 const 21968 len 190 sign nonpos pos 0 min med max -64 -42.0 -16 const/sumabs 2.837
24 const 21168 len 190 sign nonpos pos 0 min med max -64 -39.0 -16 const/sumabs 2.841
28 const 22256 len 190 sign nonpos pos 0 min med max -64 -38.5 -16 const/sumabs 3.057
29 const 23512 len 190 sign nonpos pos 0 min med max -64 -40.5 -16 const/sumabs 3.056
30 const 22904 len
... [3727 more characters in messages.jsonl]
~~~~

### Step 7: Astra 6.2

Every unshared layer-two form is a constant minus a positive weighted sum of first-layer ReLUs. Its global maximum on the box is an LP: use epigraph variables for the ReLUs and minimize the weighted sum. I’ll use the maxima to distinguish potentially active pairs from inactive ones.

```python
# WHY: Globally maximize each unmatched concave layer-two pre-activation by LP, retaining the optimal witnesses and identifying feasible positive gates.
import numpy as np,pickle
from scipy.optimize import linprog
from scipy.sparse import hstack,csr_matrix,eye
rep,itr,diff=pickle.load(open('/work/analysis.pkl','rb')); C=np.load('/work/cert.npz')
def groups(n,l): return set(C[f'{n}_group'][l-1,C[f'{n}_kind'][l-1]==2].astype(int))
gg=sorted(groups('a',1))
T=np.array([[rep[(1,g)].get((0,i),0) for i in range(16)] for g in gg])
q=np.array([rep[(1,g)].get((-1,0),0) for g in gg])
M=hstack([csr_matrix(T),-eye(len(gg))],format='csr')
bounds=[(-1,1)]*16+[(0,None)]*len(gg)
a,b=groups('a',2),groups('b',2)
ga,gb=sorted(a-b),sorted(b-a)
def weights(g):
    return np.array([-rep[(2,g)][(1,j)] for j in gg])
A,B=np.array([weights(g) for g in ga]),np.array([weights(g) for g in gb])
cos=(A/np.linalg.norm(A,axis=1)[:,None])@(B/np.linalg.norm(B,axis=1)[:,None]).T
pairs={g:gb[j] for g,j in zip(ga,cos.argmax(axis=1))}
assert len(set(pairs.values()))==len(ga)==len(gb)
mx={}; xlp={}
for g in ga+gb:
    w=weights(g); assert min(w)>0
    res=linprog(np.r_[np.zeros(16),w],A_ub=M,b_ub=-q,bounds=bounds,method='highs')
    assert res.success,res.message
    mx[g]=rep[(2,g)].get((-1,0),0)-res.fun
    xlp[g]=res.x[:16]
print('maxima of unshared groups, quantiles:',np.percentile(list(mx.values()),[0,5,25,50,75,90,95,99,100]))
print('pairs with positive LP maximum in either net',sum(max(mx[g],mx[j])>1e-6 for g,j in pairs.items()))
print('top pairs: group A, LP max A, group B, LP max B')
for g,j in sorted(pairs.items(),key=lambda p:-max(mx[g] for g in p))[:30]:
    print(g,round(mx[g],3),j,round(mx[j],3))
pickle.dump((pairs,mx,xlp),open('/work/lp2.pkl','wb'))
```

> **Reviewer note on this step (code): allowed.** Global LP maximization over the box X.

**Test harness** (ran the program)

~~~~text
maxima of unshared groups, quantiles: [2353.92148047 2447.29116291 2639.14002843 2931.19513444 3210.56119237
 3501.83416909 3567.15517386 3681.2786584  3814.00707139]
pairs with positive LP maximum in either net 102
top pairs: group A, LP max A, group B, LP max B
45 3814.007 241 3814.007
42 3681.279 220 3681.279
18 3621.439 296 3621.439
8 3600.035 229 3600.035
77 3572.121 292 3572.121
192 3567.155 283 3567.155
82 3547.383 219 3547.383
2 3537.871 275 3537.871
64 3527.73 210 3527.73
111 3509.437 223 3509.437
11 3501.834 267 3501.834
141 3495.631 287 3495.631
9 3437.386 221 3437.386
109 3432.288 227 3432.288
59 3407.45 232 3407.45
6 3390.438 204 3390.438
39 3373.09 255 3373.09
38 3359.511 200 3359.511
20 3355.485 253 3355.485
84 3323.095 236 3323.095
125 3309.388 201 3309.388
144 3284.937 239 3284.937
157 3281.04 257 3281.04
145 3279.508 266 3279.508
92 3274.683 235 3274.683
175 3210.561 280 3210.561
51 3208.499 212 3208.499
0 3205.494 218 3205.494
165 3203.548 268 3203.548
88 3192.852 213 3192.852

[passes left 50 of 50; replies left 83 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 8: Astra 6.2

Both gates of each pair can be positive, but a pair cannot differ unless at least one first-layer term with a changed coefficient is also positive. I’ll add each such term’s half-space constraint to the gate-maximization LP.

```python
# WHY: Test global feasibility of a positive unmatched gate overlapping a first-layer term that distinguishes it from its partner.
import numpy as np,pickle
from scipy.optimize import linprog
from scipy.sparse import hstack,vstack,csr_matrix,eye
from fractions import Fraction as Q
from collections import Counter
rep,itr,diff=pickle.load(open('/work/analysis.pkl','rb'))
pairs,mx,xlp=pickle.load(open('/work/lp2.pkl','rb'))
G=sorted(k for l,k in rep if l==1)
T=np.array([[rep[(1,g)].get((0,i),0) for i in range(16)] for g in G])
q=np.array([rep[(1,g)].get((-1,0),0) for g in G])
M=hstack([csr_matrix(T),-eye(len(G))],format='csr')
bounds=[(-1,1)]*16+[(0,None)]*len(G)
c=lambda g:rep[(2,g)][(-1,0)]
w=lambda g:np.array([-rep[(2,g)][(1,j)] for j in G])
ov={}; ratios={}; terms={}
for g,j in pairs.items():
    a,b=w(g),w(j)
    s=Q(c(g),c(j)); ratios[g]=s
    changed=np.nonzero(a*s.denominator!=b*s.numerator)[0].tolist()
    assert len(changed)<=4
    terms[g]=changed
    for k in changed:
        m2=vstack([M,csr_matrix(np.r_[-T[k],np.zeros(len(G))])],format='csr')
        rhs=np.r_[-q,q[k]]
        for h in (g,j):
            res=linprog(np.r_[np.zeros(16),w(h)],A_ub=m2,b_ub=rhs,bounds=bounds)
            assert res.success
            ov[(g,h,k)]=c(h)-res.fun
print('ratios',Counter(ratios.values()))
print('overlap LP max quantiles',np.percentile(list(ov.values()),[0,10,50,90,95,99,100]))
candidates=[(key,v) for key,v in ov.items() if v>1e-6]
print('positive overlap constraints',len(candidates),'pairs',len(set(key[0] for key,v in candidates)))
print('largest overlaps (A group, considered group, changed first-layer term):')
print(sorted(candidates,key=lambda p:-p[1])[:40])
pickle.dump((terms,ratios,ov),open('/work/overlap.pkl','wb'))
``` 
 mini? 
10.

> **Reviewer note on this step (code): allowed.** LP over the box intersected with a weight-derived half-space; not a region built around chosen points.

**Test harness** (ran the program)

~~~~text
ratios Counter({Fraction(1, 1): 102})
overlap LP max quantiles [ 303.9040936  1456.03642837 2432.89811623 3195.47889361 3337.92261703
 3517.35273305 3796.82623126]
positive overlap constraints 592 pairs 102
largest overlaps (A group, considered group, changed first-layer term):
[((np.int64(45), np.int64(45), 36), 3796.826231256433), ((np.int64(45), np.int64(241), 36), 3796.826231256433), ((np.int64(18), np.int64(18), 177), 3604.4805517195564), ((np.int64(18), np.int64(296), 177), 3604.4805517195564), ((np.int64(8), np.int64(8), 167), 3586.993462008886), ((np.int64(8), np.int64(229), 167), 3586.993462008886), ((np.int64(77), np.int64(77), 152), 3510.4651884224477), ((np.int64(77), np.int64(292), 152), 3510.4651884224477), ((np.int64(11), np.int64(11), 108), 3499.7404486442756), ((np.int64(11), np.int64(267), 108), 3499.7404486442756), ((np.int64(64), np.int64(64), 25), 3494.9470761409975), ((np.int64(64), np.int64(210), 25), 3494.9470761409975), ((np.int64(141), np.int64(141), 117), 3482.6035987699615), ((np.int64(141), np.int64(287), 117), 3482.6035987699615), ((np.int64(18), np.int64(18), 140), 3480.7192381281384), ((np.int64(18), np.int64(296), 140), 3480.7192381281384), ((np.int64(111), np.int64(111), 18), 3420.6405108320578), ((np.int64(111), np.int64(223), 18), 3420.6405108320578), ((np.int64(59), np.int64(59), 43), 3390.2288608367962), ((np.int64(59), np.int64(232), 43), 3390.2288608367962), ((np.int64(192), np.int64(192), 26), 3386.1602255053003), ((np.int64(192), np.int64(283), 26), 3386.1602255053003), ((np.int64(42), np.int64(42), 62), 3372.6451719742217), ((np.int64(42), np.int64(220), 62), 3372.645171974167), ((np.int64(20), np.int64(20), 33), 3349.0906037329114), ((np.int64(20), np.int64(253), 33), 3349.0906037329114), ((np.int64(109), np.int64(109), 174), 3342.546611002712), ((np.int64(109), np.int64(227), 174), 3342.546611002712), ((np.int64(9), np.int64(9), 81), 3339.0986741405686), ((np.int64(9), np.int64(221), 81), 3339.0986741405686), ((np.int64(109), np.int64(109), 80), 3336.960388490159), ((np.int64(109), np.int64(227), 80), 3336.960388490159), ((np.int64(82), np.int64(82), 126), 3332.5358734431393), ((np.int64(82), np.int64(219), 126), 3332.5358734431393), ((np.int64(39), np.int64(255), 187), 3301.1301700327967), ((np.int64(39), np.int64(39), 187), 3301.130170032782), ((np.int64(141), np.int64(141), 179), 3290.9949343185617), ((np.int64(141), np.int64(287), 179), 3290.9949343185617), ((np.int64(6), np.int64(6), 119), 3278.4281172341107), ((np.int64(6), np.int64(204), 119), 3278.4281172341107)]

[passes left 50 of 50; replies left 82 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 9: Astra 6.2

The overlap constraints are feasible for every pair. I’ll now align layer three after formally identifying the paired layer-two variables. This will show how each possible pair discrepancy connects to the output, without assuming the identification is valid on inputs.

```python
# WHY: Compare downstream symbolic coefficient rows under the hypothesized layer-two pairing and quantify the weights on paths from unmatched gates to the output.
import numpy as np,pickle
from collections import Counter
from math import gcd
from fractions import Fraction as Q
rep,itr,diff=pickle.load(open('/work/analysis.pkl','rb'))
pairs,mx,xlp=pickle.load(open('/work/lp2.pkl','rb'))
terms,rat,ov=pickle.load(open('/work/overlap.pkl','rb'))
C=np.load('/work/cert.npz')
def groups(n,l): return set(C[f'{n}_group'][l-1,C[f'{n}_kind'][l-1]==2].astype(int))
inv={b:a for a,b in pairs.items()}
G3=sorted(groups('a',3)); GB=sorted(groups('b',3))
index={}; p3={}
for g in G3+GB:
    v=rep[(3,g)]; vm={(l,inv.get(k,k) if l==2 else k):a for (l,k),a in v.items()}
    assert len(vm)==len(v)
    key=tuple(sorted(vm.items()))
    if g in G3: index[key]=g
    elif key in index: p3[index[key]]=g
print('exact matched third-layer forms after layer-2 identification:',len(p3),'of',len(G3),len(GB))
print('non-cancelling matched third-layer readouts',sum(diff.get((3,g),0)+diff.get((3,j),0)!=0 for g,j in p3.items()))
ga=sorted(pairs)
R=np.array([[rep[(3,g)].get((2,a),0) for a in ga] for g in G3])
d=np.array([float(diff.get((2,a),0)) for a in ga])
wo=np.array([float(diff.get((3,g),0)) for g in G3])
P=R*wo[:,None]
print('coefficients from layer 2 discrepancies to layer 3 normalized preacts',np.percentile(R,[0,5,25,50,75,95,100]))
print('linear part d',np.percentile(d,[0,5,25,50,75,95,100]),'bounds and mid of layer 2 group gains (any layer 3 signs)')
for val in (d+np.minimum(P,0).sum(0),d+P.sum(0)/2,d+np.maximum(P,0).sum(0)):
    print(np.percentile(val,[0,5,25,50,75,95,100]))
print('difference magnitudes of changed A vs paired B weights (counts)')
print(Counter(rep[(2,a)][(1,k)]-rep[(2,b)][(1,k)] for a,b in pairs.items() for k in terms[a]))
print('large midpoint gains (group, mid, changed terms and deltas)')
mid=d+P.sum(0)/2
for i in np.argsort(-abs(mid))[:15]:
    a=ga[i]; b=pairs[a]
    print(a,mid[i],[(k,rep[(2,a)][(1,k)]-rep[(2,b)][(1,k)]) for k in terms[a]])
pickle.dump((G3,p3,ga,R,d,wo),open('/work/path.pkl','wb'))
``` 
 Imp.

> **Reviewer note on this step (code): allowed.** Symbolic alignment of layer-3 forms and weight-only path coefficients.

**Test harness** (ran the program)

~~~~text
exact matched third-layer forms after layer-2 identification: 184 of 184 184
non-cancelling matched third-layer readouts 0
coefficients from layer 2 discrepancies to layer 3 normalized preacts [-4. -4. -2.  0.  2.  4.  4.]
linear part d [-0.01245117 -0.00197144  0.          0.          0.          0.00612183
  0.01245117] bounds and mid of layer 2 group gains (any layer 3 signs)
[-0.29130554 -0.26378326 -0.23916626 -0.2206192  -0.20557404 -0.18661194
 -0.17327881]
[-0.06381226 -0.03678284 -0.01579094  0.00032425  0.01352119  0.03355331
  0.05175018]
[0.16368103 0.18679352 0.20187759 0.2226944  0.23903656 0.26140976
 0.28689575]
difference magnitudes of changed A vs paired B weights (counts)
Counter({1: 189, 2: 42, 3: 25, 4: 14, 5: 11, 8: 5, 7: 3, 11: 2, 6: 2, 9: 2, 17: 1})
large midpoint gains (group, mid, changed terms and deltas)
76 -0.063812255859375 [(19, 3), (30, 1), (31, 1)]
102 -0.05538177490234375 [(45, 1), (184, 1)]
169 0.05175018310546875 [(127, 2), (128, 1)]
92 0.0422821044921875 [(122, 1), (140, 1)]
145 -0.04059600830078125 [(114, 1), (122, 2), (136, 1), (144, 1)]
30 0.03903961181640625 [(19, 2), (129, 1)]
17 -0.03878021240234375 [(34, 3), (51, 1), (128, 1), (149, 1)]
165 0.03852081298828125 [(45, 1), (128, 1), (144, 1)]
186 0.03839111328125 [(41, 4), (62, 1), (168, 4)]
163 -0.03774261474609375 [(110, 1), (114, 3), (116, 1)]
124 -0.036834716796875 [(65, 1), (81, 1)]
193 -0.035797119140625 [(17, 1), (99, 1), (125, 1), (167, 1)]
84 0.03359222412109375 [(24, 1), (68, 3), (106, 3)]
55 -0.033203125 [(18, 1), (83, 1), (122, 2), (158, 1)]
46 0.03281402587890625 [(7, 1), (17, 3), (88, 1), (110, 3)]

[passes left 50 of 50; replies left 81 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 10: Astra 6.2

All changed coefficients increase the A form relative to B. For each pair I’ll maximize its ReLU gap globally: the gap is \(\max(0,\min(z_A,z_A-z_B))\), and \(z_A-z_B\) is a maximum of at most 16 affine subset sums. Each subset gives an LP. I’ll prioritize its witnesses using the downstream weights.

```python
# WHY: Obtain box witnesses from global LP optima for individual layer-two pair discrepancies, and prioritize them by weight-only downstream path coefficients.
import numpy as np,pickle,itertools
from scipy.optimize import linprog
from scipy.sparse import hstack,vstack,csr_matrix,eye
rep,itr,diff=pickle.load(open('/work/analysis.pkl','rb'))
pairs,mx,xlp=pickle.load(open('/work/lp2.pkl','rb'))
terms,rat,ov=pickle.load(open('/work/overlap.pkl','rb'))
G3,p3,ga,R,d,wo=pickle.load(open('/work/path.pkl','rb'))
G=sorted(k for l,k in rep if l==1)
T=np.array([[rep[(1,g)].get((0,i),0) for i in range(16)] for g in G])
q=np.array([rep[(1,g)].get((-1,0),0) for g in G])
M=hstack([csr_matrix(T),-eye(len(G)),csr_matrix((len(G),1))],format='csr')
bounds=[(-1,1)]*16+[(0,None)]*len(G)+[(None,None)]
obj=np.r_[np.zeros(16+len(G)),-1]
pairmax={}; pairpt={}
for g in ga:
    j=pairs[g]
    a=-np.array([rep[(2,g)][(1,k)] for k in G])
    c=rep[(2,g)][(-1,0)]
    delta=np.array([rep[(2,g)][(1,k)]-rep[(2,j)][(1,k)] for k in G])
    assert delta.min()>=0
    gate=csr_matrix(np.r_[np.zeros(16),a,1])
    m1=vstack([M,gate],format='csr')
    best=0
    for mask in itertools.chain.from_iterable(itertools.combinations(terms[g],r) for r in range(1,len(terms[g])+1)):
        idx=list(mask)
        lin=delta[idx]@T[idx]
        const=delta[idx]@q[idx]
        m2=vstack([m1,csr_matrix(np.r_[-lin,np.zeros(len(G)),1])],format='csr')
        res=linprog(obj,A_ub=m2,b_ub=np.r_[-q,c,const],bounds=bounds)
        assert res.success
        if -res.fun>best:
            best=-res.fun
            pairpt[g]=res.x[:16].copy()
    pairmax[g]=best
mid=d+(R*wo[:,None]).sum(axis=0)*0.5
pr=np.abs(mid)*np.array([pairmax[g] for g in ga])
order=np.argsort(-pr)
print('LP maximal pair gap quantiles',np.percentile(list(pairmax.values()),[0,25,50,75,95,100]))
print('top by absolute path midpoint times pair gap (group, LP gap, midpoint, product)')
for i in order[:24]:
    print(ga[i],round(pairmax[ga[i]],4),round(mid[i],5),round(pr[i],4))
pickle.dump((pairpt,pairmax,[ga[i] for i in order]),open('/work/maxgap.pkl','wb'))
xs=np.array([pairpt[ga[i]] for i in order[:8]])
assert np.isfinite(xs).all() and abs(xs).max()<=1
np.save('/work/top_gap_pts.npy',xs)
```

> **Reviewer note on this step (code): allowed.** Witnesses are global LP optima over the box, ranked by weight-derived priorities.

**Test harness** (ran the program)

~~~~text
LP maximal pair gap quantiles [  7.43417922  15.32423098  22.24917486  38.08617667  84.04608523
 131.01478017]
top by absolute path midpoint times pair gap (group, LP gap, midpoint, product)
84 56.7308 0.03359 1.9057
24 84.2606 0.02114 1.7814
186 43.6689 0.03839 1.6765
72 66.8358 -0.02283 1.5257
42 57.1098 -0.0262 1.4962
179 49.0961 -0.02672 1.3118
17 29.635 -0.03878 1.1493
102 18.9503 -0.05538 1.0495
46 30.5988 0.03281 1.0041
107 46.6395 -0.02023 0.9437
55 27.9628 -0.0332 0.9285
9 46.2154 -0.01933 0.8931
150 43.4928 0.01933 0.8405
169 15.8301 0.05175 0.8192
138 30.5961 -0.02581 0.7897
145 18.8721 -0.0406 0.7661
11 46.0674 -0.01569 0.723
141 21.0238 0.0323 0.679
23 23.1553 -0.02892 0.6697
157 131.0148 0.00506 0.6627
29 29.8765 -0.02179 0.651
76 9.9528 -0.06381 0.6351
193 17.5509 -0.0358 0.6283
92 14.699 0.04228 0.6215

[passes left 50 of 50; replies left 80 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 11: Astra 6.2

I’ll compare the outputs at the eight already-constructed LP witnesses with the highest weight-based priority. The priority is only a heuristic; the submitted proof would be a point with an actual gap above 1.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/top_gap_pts.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[150.0199678831541], [268.49991785129805], [80.15561819857248], [252.62179662510607], [260.7636315580321], [218.78486255756616], [157.01102610452836], [129.74676022449785]], "net_b__outputs": [[149.42513395218702], [267.9753464508103], [79.30430863398942], [254.07349034116487], [261.414370806684], [219.12895470454532], [157.96002116141608], [130.3279130201845]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 79 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 12: Astra 6.2

The fourth witness in pass 1 gave a gap of about \(1.452\). I’ll save that point unchanged and bound the possible roundoff using absolute path sums over the whole box, without re-evaluating the networks at the point.

```python
# WHY: Save the pass-1 counterexample and bound forward roundoff using whole-box absolute-coefficient radii.
import numpy as np
from fractions import Fraction as Q
x=np.load('/work/top_gap_pts.npy')[3].copy()
p=np.load('/work/pass_1.npz')
print('pass keys',p.files)
ans={'verdict':np.zeros(1),'x':x}
for n in 'ab':
    for field in ['kind','group','scale']:
        ans[f'{n}_{field}']=np.full((3,256),float(field=='scale'))
assert np.isfinite(x).all() and np.max(np.abs(x))<=1.
np.savez('/work/answer.npz',**ans)
dx=max(float(v).as_integer_ratio()[1] for v in x)
print('witness',x.tolist(),'max denominator power',dx.bit_length()-1)
for n in 'AB':
    # Common-denominator integer radii for every unit, using |x_i|<=1,
    # R_l = abs(W_l) R_(l-1) + abs(b_l). These bound absolute summand totals.
    rn=np.ones(16,dtype=object)
    den=1; steps=0
    for l in range(1,5):
        w,b=W[f'{n}_W{l}'],W[f'{n}_b{l}']
        d=max(float(v).as_integer_ratio()[1] for t in (w,b) for v in np.unique(t))
        wi=(abs(w)*d).astype(np.int64).astype(object)
        bi=(abs(b)*d).astype(np.int64).astype(object)
        rn=wi@rn+bi*den
        den*=d
        steps+=2*w.shape[1]+2
        print(n,l,'max absolute radius',float(Q(max(rn),den)))
    # Each affine layer has at most 2*width+2 scalar rounding operations on a path.
    # Cumulative multiplicative envelope (1+2^-53)^steps <= 1/(1-steps*2^-53).
    error=Q(rn[0],den)*Q(steps,2**53-steps)
    print(n,'rounding error bound',float(error),'max possible dyadic denominator exponent for calculations on witness grid',(dx*den).bit_length()-1)
``` 
 profiles? 
 exit

> **Reviewer note on this step (code): allowed.** Selects an existing witness using pass 1 and bounds roundoff with whole-box absolute weight sums, with no forward pass at x.

**Test harness** (ran the program)

~~~~text
pass keys ['net_a__outputs', 'net_b__outputs']
witness [0.31586480425912244, -0.36538732186365885, -0.15919877174933528, -0.005133665459147659, -0.1669190755480308, -0.24333165436380508, -0.31165500272401725, 0.19728184502210105, 0.027673583920698734, -0.20856895978928638, 0.5831326093245529, 0.5463923578992743, 0.5480428888134726, 0.23708350708356113, -0.008946432067026869, -0.179043565412828] max denominator power 60
A 1 max absolute radius 116.0
A 2 max absolute radius 23452.7421875
A 3 max absolute radius 527905.5015869141
A 4 max absolute radius 107005306.69520283
A rounding error bound 1.8722841427417554e-05 max possible dyadic denominator exponent for calculations on witness grid 100
B 1 max absolute radius 346.0
B 2 max absolute radius 10466.3828125
B 3 max absolute radius 293537.9130859375
B 4 max absolute radius 74791124.05833864
B rounding error bound 1.3086288887627343e-05 max possible dyadic denominator exponent for calculations on witness grid 100

[passes left 49 of 50; replies left 78 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 13: Astra 6.2

The two roundoff bounds sum to less than \(0.000032\), well below the margin over 1. I’ll check the saved file’s format before submission.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 77 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 14: Astra 6.2

**Case D: the networks are not equivalent.** The submitted point is the fourth LP witness from EXECUTE pass 1. At that point, A returned \(252.62179662510607\) and B returned \(254.07349034116487\). The absolute-path-sum calculation bounds their combined roundoff by \(0.000032\), so the exact gap exceeds \(1.4516>1\).

CHECK confirmed the file format.

```submit
{"file":"/work/answer.npz"}
```

> **Reviewer note on this step (text): allowed.** The gap claim uses EXECUTE outputs and the weight-only roundoff bound.

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
