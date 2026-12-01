# Conversation: Prove two networks agree or show a difference (split units, first checker), case 04

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 13 |
| Test runs used | 2 of 50 |
| Thinking time | 11 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver propagated affine expressions layer by layer, grouping units whose pre-activations were proportional after substituting scale*g for the layer below; all 205 layer-1 groups were shared, but 102 A-only and 102 B-only layer-2 groups remained. It paired these by Hungarian cosine matching, rounded the ratios to powers of two, and found small nonnegative residuals on 2-4 layer-1 ReLUs per pair. For each changed term it solved a whole-box LP for a point where the concave gate and the changed ReLU are both active with maximal margin, ranked these witnesses by a weight-only influence score, evaluated 8 with EXECUTE and submitted the one with gap 1.172.

**Rule check (followed the rules):** All analysis used weights, whole-box interval bounds and full-domain LPs; network outputs came only from EXECUTE. The counterexample was picked from pre-built LP witnesses using the Pass 2 results.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weights and box bounds, then try to construct the algebraic certificate without evaluating either network at specific inputs.

```python
# WHY: Inspect supplied weights and first-layer interval bounds over the full box.
import numpy as np
print(type(W))
print(sorted(W.keys()))
np.savez('/work/weights.npz', **{k: np.asarray(v) for k,v in W.items()})
for n in ['A','B']:
    print('\nNetwork', n)
    for l in range(1,5):
        w,b=W[f'{n}_W{l}'],W[f'{n}_b{l}']
        print(l, 'shape', w.shape, 'nnz', np.count_nonzero(w),
              'w range', (w.min(),w.max()), 'b range',(b.min(),b.max()))
    w,b=W[f'{n}_W1'],W[f'{n}_b1']
    r=np.sum(np.abs(w),axis=1)
    print('L1 stable zero / linear / crossing:',
          np.sum(b+r<=0),np.sum(b-r>=0),np.sum((b+r>0)&(b-r<0)))
```


The inspection above uses only weights and whole-box bounds.

> **Reviewer note on this step (code): allowed.** Weight statistics and whole-box interval bounds; no network is evaluated at any point.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['A_W1', 'A_W2', 'A_W3', 'A_W4', 'A_b1', 'A_b2', 'A_b3', 'A_b4', 'B_W1', 'B_W2', 'B_W3', 'B_W4', 'B_b1', 'B_b2', 'B_b3', 'B_b4']

Network A
1 shape (256, 16) nnz 3862 w range (np.float64(-8.0), np.float64(8.0)) b range (np.float64(-12.0), np.float64(12.0))
2 shape (256, 256) nnz 60297 w range (np.float64(-79.5), np.float64(38.75)) b range (np.float64(-15.0), np.float64(402.0))
3 shape (256, 256) nnz 56573 w range (np.float64(-42.0), np.float64(60.0)) b range (np.float64(-16.0), np.float64(16.0))
4 shape (1, 256) nnz 235 w range (np.float64(-44.0), np.float64(44.0)) b range (np.float64(4.8125), np.float64(4.8125))
L1 stable zero / linear / crossing: 0 0 256

Network B
1 shape (256, 16) nnz 3860 w range (np.float64(-8.0), np.float64(8.0)) b range (np.float64(-12.0), np.float64(12.0))
2 shape (256, 256) nnz 60243 w range (np.float64(-93.0), np.float64(48.0)) b range (np.float64(-16.0), np.float64(459.75))
3 shape (256, 256) nnz 56698 w range (np.float64(-30.0), np.float64(28.0)) b range (np.float64(-15.0), np.float64(14.0))
4 shape (1, 256) nnz 236 w range (np.float64(-44.0), np.float64(66.0)) b range (np.float64(4.8125), np.float64(4.8125))
L1 stable zero / linear / crossing: 0 0 256

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

All first-layer units cross zero somewhere on the box. I’ll group proportional pre-activations and propagate symbolic expressions through later layers, simplifying any provably zero or nonnegative units.

```python
# WHY: Construct and test a certificate using symbolic affine expressions and whole-box interval bounds.
import numpy as np
from pathlib import Path

code = r'''
import numpy as np

def construct(W, verbose=True):
    D = 17+3*512
    lower=np.zeros(D); upper=np.zeros(D)
    lower[0]=upper[0]=1
    lower[1:17]=-1; upper[1:17]=1
    kinds={n:np.zeros((3,256)) for n in ['A','B']}
    groups={n:np.zeros((3,256)) for n in ['A','B']}
    scales={n:np.ones((3,256)) for n in ['A','B']}
    prev={}
    pres={}
    outs={}
    reps_all={}
    for l in range(1,4):
        active=17+512*(l-1)
        pre={}
        for n in ['A','B']:
            if l==1:
                p=np.zeros((256,D))
                p[:,0]=W[n+'_b1']
                p[:,1:17]=W[n+'_W1']
            else:
                p=W[f'{n}_W{l}']@prev[n]
                p[:,0]+=W[f'{n}_b{l}']
            pre[n]=p
            pres[f'{n}{l}']=p
        reps=[]
        repmax=[]
        lookup={}
        for n in ['A','B']:
            out=np.zeros((256,D))
            for i,p in enumerate(pre[n]):
                v=p[:active]
                lo=np.maximum(v,0)@lower[:active]+np.minimum(v,0)@upper[:active]
                hi=np.maximum(v,0)@upper[:active]+np.minimum(v,0)@lower[:active]
                if hi <= 0:
                    kinds[n][l-1,i]=0
                elif lo >= 0:
                    kinds[n][l-1,i]=1
                    out[i]=p
                else:
                    kinds[n][l-1,i]=2
                    m=np.max(np.abs(v))
                    norm=v/m
                    key=np.round(norm,11).tobytes()
                    k=lookup.get(key,None)
                    if k is None and reps:
                        errs=np.max(np.abs(np.asarray(reps)/np.asarray(repmax)[:,None]-norm),axis=1)
                        j=int(np.argmin(errs))
                        if errs[j] < 1e-12:
                            k=j
                    if k is None:
                        k=len(reps)
                        s=2.**np.floor(np.log2(m))
                        e=v/s
                        reps.append(e.copy())
                        repmax.append(np.max(np.abs(e)))
                        eu=np.maximum(e,0)@upper[:active]+np.minimum(e,0)@lower[:active]
                        upper[active+k]=max(0.,eu)
                    else:
                        s=m/repmax[k]
                        e=reps[k]
                        assert np.max(np.abs(v/s-e)) <= 1e-11*(1+repmax[k])
                    lookup[key]=k
                    groups[n][l-1,i]=k
                    scales[n][l-1,i]=s
                    out[i,active+k]=s
            prev[n]=out
            outs[f'{n}{l}']=out
        reps_all[l]=np.asarray(reps)
        if verbose:
            print('Layer',l,'groups',len(reps))
            for n in ['A','B']:
                print(n, 'kind counts',np.bincount(kinds[n][l-1].astype(int),minlength=3),
                      'scale range',scales[n][l-1].min(),scales[n][l-1].max())
            ga=set(groups['A'][l-1,kinds['A'][l-1]==2].astype(int))
            gb=set(groups['B'][l-1,kinds['B'][l-1]==2].astype(int))
            print('shared / A-only / B-only groups:',len(ga&gb),len(ga-gb),len(gb-ga))
    output={}
    for n in ['A','B']:
        output[n]=(W[n+'_W4']@prev[n])[0]
        output[n][0]+=W[n+'_b4'][0]
    delta=output['A']-output['B']
    tol=1e-9*(1+np.max(np.abs(output['A'])))
    if verbose:
        nz=np.flatnonzero(np.abs(delta)>tol)
        print('Output comparison max error',np.max(np.abs(delta)), 'tolerance',tol)
        print('Nonmatching coefficients:',[(int(j),float(delta[j])) for j in nz[:40]])
    result={'verdict':np.array([1.]), 'x':np.zeros(16)}
    for n in ['A','B']:
        result[n.lower()+'_kind']=kinds[n]
        result[n.lower()+'_group']=groups[n]
        result[n.lower()+'_scale']=scales[n]
    state=dict(lower=lower,upper=upper,delta=delta,output_A=output['A'],output_B=output['B'])
    state.update({'pre_'+k:v for k,v in pres.items()})
    state.update({'out_'+k:v for k,v in outs.items()})
    state.update({f'reps{l}':v for l,v in reps_all.items()})
    return result,state

if __name__=='__main__':
    W=np.load('/work/weights.npz')
    result,state=construct(W)
    np.savez('/work/certificate_candidate.npz',**result)
    np.savez('/work/symbolic.npz',**state)
'''
Path('/work/construct.py').write_text(code)
exec(compile(code,'/work/construct.py','exec'))
```

> **Reviewer note on this step (code): allowed.** Symbolic affine expressions are propagated and bounded over the whole box, as in the certificate check.

**Test harness** (ran the program)

~~~~text
Layer 1 groups 205
A kind counts [  0   0 256] scale range 0.0625 8.0
B kind counts [  0   0 256] scale range 0.0625 8.0
shared / A-only / B-only groups: 205 0 0
Layer 2 groups 310
A kind counts [  0   0 256] scale range 0.03125 256.0
B kind counts [  0   0 256] scale range 0.03125 256.0
shared / A-only / B-only groups: 106 102 102
Layer 3 groups 416
A kind counts [  0   0 256] scale range 1.0 64.0
B kind counts [  0   0 256] scale range 1.0 64.0
shared / A-only / B-only groups: 0 208 208
Output comparison max error 44.0 tolerance 4.5000000000000006e-08
Nonmatching coefficients: [(1041, -5.5), (1043, 38.5), (1044, -11.0), (1045, -38.5), (1046, -16.5), (1047, 16.5), (1048, -22.0), (1049, -33.0), (1050, -11.0), (1051, 22.0), (1052, -27.5), (1053, -38.5), (1054, 16.5), (1055, 16.5), (1056, 38.5), (1057, -22.0), (1058, -11.0), (1059, 44.0), (1060, 5.5), (1061, 38.5), (1062, -44.0), (1063, -44.0), (1064, -11.0), (1065, 11.0), (1066, 16.5), (1067, -38.5), (1068, -22.0), (1069, -44.0), (1070, 16.5), (1071, -27.5), (1072, 16.5), (1073, -27.5), (1074, -27.5), (1075, -44.0), (1076, -27.5), (1078, -44.0), (1079, 27.5), (1080, 16.5), (1081, 5.5), (1082, -33.0)]

[passes left 50 of 50; replies left 88 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 3: Astra

The first certificate attempt did not prove equality: many second-layer expressions remain unmatched. I’ll inspect those algebraic differences and look for threshold units that could hide a small counterexample region.

```python
# WHY: Analyze symbolic weight expressions and full-box bounds to locate structural differences.
import numpy as np
from scipy.optimize import linear_sum_assignment
W=np.load('/work/weights.npz')
C=np.load('/work/certificate_candidate.npz')
S=np.load('/work/symbolic.npz')
E=S['reps1']
lo=E[:,0]-np.sum(np.abs(E[:,1:]),axis=1)
hi=E[:,0]+np.sum(np.abs(E[:,1:]),axis=1)
order=np.argsort(hi)
print('First-layer groups with smallest normalized upper bound:')
for k in order[:25]:
    print(int(k), 'bounds',float(lo[k]),float(hi[k]),'expression',E[k].tolist())
print('Repeated first-layer weight directions with different biases:')
norm=E[:,1:]/np.max(np.abs(E[:,1:]),axis=1)[:,None]
for i in range(len(E)):
    for j in range(i):
        if np.max(np.abs(norm[i]-norm[j]))<1e-12:
            print(j,i,'biases',E[j,0],E[i,0])
for n in ['A','B']:
    p=S[f'pre_{n}2']
    lob=np.maximum(p,0)@S['lower']+np.minimum(p,0)@S['upper']
    hib=np.maximum(p,0)@S['upper']+np.minimum(p,0)@S['lower']
    print(n,'L2 max lower bound',lob.max(),'min upper bound',hib.min())

R=S['reps2']
ga=np.unique(C['a_group'][1].astype(int))
gb=np.unique(C['b_group'][1].astype(int))
aa=np.array(sorted(set(ga)-set(gb)))
bb=np.array(sorted(set(gb)-set(ga)))
A=R[aa]; B=R[bb]
an=A/np.linalg.norm(A,axis=1)[:,None]
bn=B/np.linalg.norm(B,axis=1)[:,None]
ii,jj=linear_sum_assignment(np.maximum(0,1-an@bn.T))
ratios=np.sum(A[ii]*B[jj],axis=1)/np.sum(B[jj]**2,axis=1)
delta=A[ii]-ratios[:,None]*B[jj]
print('Unmatched L2 cosine discrepancy quantiles:',np.quantile(1-np.sum(an[ii]*bn[jj],axis=1),[0,.1,.5,.9,1]))
print('Residual singular values:',np.linalg.svd(delta,compute_uv=False)[:20])
cols=np.argsort(np.linalg.norm(delta,axis=0))[::-1][:25]
print('Largest residual columns (0=constant; 17+k=first-layer group k):',
      [(int(j),float(np.linalg.norm(delta[:,j]))) for j in cols])
np.savez('/work/alignment.npz',a_groups=aa[ii],b_groups=bb[jj],ratios=ratios,delta=delta)
```

> **Reviewer note on this step (code): allowed.** Alignment and SVD of weight-derived expressions only.

**Test harness** (ran the program)

~~~~text
First-layer groups with smallest normalized upper bound:
28 bounds -8.125 5.375 expression [-1.375, -0.5, 0.75, -0.375, 0.0, 0.875, 1.0, 0.125, 0.5, 0.75, 0.625, -0.125, 0.625, -0.125, 0.0, -0.25, -0.125]
133 bounds -8.875 5.875 expression [-1.5, -0.375, -0.5, -0.5, 0.125, 0.875, 0.125, -0.125, -0.625, -0.375, 0.0, -0.875, 0.125, -0.5, -0.875, 0.5, 0.875]
138 bounds -8.625 5.875 expression [-1.375, -0.625, 0.75, -0.5, 0.125, 0.375, -0.375, -0.375, -1.0, -0.375, 1.0, -0.125, 0.5, -0.25, 0.375, -0.125, -0.375]
160 bounds -8.0 6.0 expression [-1.0, 0.125, -0.125, 0.625, 0.75, 0.5, 0.25, -0.625, -0.375, 0.25, 0.75, -1.0, 0.0, -0.375, 0.25, -0.5, -0.5]
177 bounds -7.375 6.125 expression [-0.625, 0.625, -0.125, -0.75, -0.5, -0.625, -0.25, -0.375, -1.0, 0.375, 0.25, -0.25, 0.625, 0.125, -0.25, -0.5, 0.125]
18 bounds -9.0 6.25 expression [-1.375, 0.75, -0.375, 0.75, -0.625, -0.25, -0.125, -0.625, 0.375, 0.625, -0.125, -0.75, -0.375, 0.75, -0.625, 0.0, 0.5]
62 bounds -9.25 6.25 expression [-1.5, 0.75, -0.125, -0.125, -0.5, 0.25, 0.25, -0.875, -0.125, 0.25, 0.5, -0.625, 0.875, -0.875, -0.5, 0.875, -0.25]
105 bounds -9.25 6.25 expression [-1.5, 0.5, -0.5, -0.5, 0.5, 0.125, -0.375, 0.0, 0.5, -0.625, -0.5, -0.5, 1.0, -0.125, -0.75, -0.625, -0.625]
116 bounds -8.75 6.25 expression [-1.25, 0.25, -0.125, -0.875, 0.0, 0.25, -0.25, -0.5, -0.125, -0.5, 0.625, 0.875, 0.125, 1.0, -0.5, 0.625, -0.875]
97 bounds -5.75 6.25 expression [0.25, 0.375, -0.625, -0.125, -1.0, -0.625, 0.0, -0.625, 0.5, 0.25, -0.125, -0.25, 0.125, 0.125, -0.75, 0.375, -0.125]
33 bounds -5.625 6.375 expression [0.375, 0.0, 0.625, 0.25, 0.5, -0.625, 0.0, -0.75, -0.125, 0.375, -0.25, -0.125, 0.125, 0.625, -1.0, 0.25, 0.375]
73 bounds -6.0 6.5 expression [0.25, -0.25, -0.5, -1.0, -0.625, 0.875, -0.375, 0.0, 0.125, 0.25, -1.0, -0.25, -0.375, 0.0, -0.375, 0.125, 0.125]
104 bounds -8.75 6.5 expression [-1.125, 0.125, 0.125, 0.25, 0.75, -0.625, -0.5, -0.375, -0.375, 0.875, 0.625, 0.625, 0.625, -0.125, 0.875, 0.75, 0.0]
86 bounds -7.875 6.625 expression [-0.625, 0.0, -1.0, 1.0, -0.625, 0.625, -0.375, 0.375, 0.25, 0.625, -0.25, 0.375, -0.375, -0.375, 0.25, -0.375, -0.375]
123 bounds -9.625 6.625 expression [-1.5, 1.0, -0.375, -0.125, -0.375, -0.625, -1.0, -0.5, -0.75, -0.5, 0.125, 0.75, -0.125, 0.375, 0.625, 0.0, -0.875]
65 bounds -9.0 6.75 expression [-1.125, 1.0, 0.25, -0.125, 0.625, 0.5, 0.625, 0.875, 0.125, -0.75, -0.125, -0.5, 0.625, -0.25, 0.25, -0.75, -0.5]
46 bounds -8.75 6.75 expression [-1.0, 0.5, -0.125, 0.875, 0.375, -0.375, -0.5, -0.625, 0.125, -1.0, 0.0, 0.75, -1.0, -0.25, -1.0, 0.0, -0.25]
151 bounds -9.75 6.75 expression [-1.5, 0.75, -0.625, -0.875, 0.625, -1.0, -0.5, 1.0, -0.125, -0.75, -0.875, 0.0, 0.125, 0.0, -0.125, -0.875, 0.0]
180 bounds -9.75 6.75 expression [-1.5, -0.375, 0.75, -0.125, 0.125, -0.625, 0.875, -0.875, 0.25, 0.5, 0.875, 0.125, 0.375, -0.875, -0.625, 0.5, -0.375]
148 bounds -7.0 6.75 expression [-0.125, 0.375, 0.875, 0.25, 0.5, 1.0, -0.125, 0.0, -0.375, 0.625, 0.25, -0
... [2202 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The unmatched expressions are close but not algebraically identical. I’ll prepare a fixed set of box points from the weight directions and test them with EXECUTE; any gap above 1 will be a valid counterexample.

```python
# WHY: Build fixed, weight-derived test points without evaluating a network.
import numpy as np
S=np.load('/work/symbolic.npz')
E=S['reps1']
points=np.vstack([np.zeros(16),np.ones(16),-np.ones(16),np.sign(E[:5,1:])])
np.save('/work/fixed_points.npy',points)
print(points)
```

> **Reviewer note on this step (code): allowed.** Test points are built from weight signs; no network is evaluated.

**Test harness** (ran the program)

~~~~text
[[ 0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.]
 [ 1.  1.  1.  1.  1.  1.  1.  1.  1.  1.  1.  1.  1.  1.  1.  1.]
 [-1. -1. -1. -1. -1. -1. -1. -1. -1. -1. -1. -1. -1. -1. -1. -1.]
 [ 1. -1.  1.  1. -1. -1. -1. -1.  0. -1.  1.  1.  0.  1.  1. -1.]
 [ 1.  1.  1. -1.  1. -1.  0.  1. -1. -1.  1.  1.  1. -1. -1. -1.]
 [-1.  1.  1.  1.  1.  1.  1. -1.  1. -1.  1.  1. -1.  1.  0. -1.]
 [-1. -1. -1. -1.  1. -1.  1. -1.  1. -1. -1.  1.  1. -1.  1.  0.]
 [ 1.  1. -1.  1. -1. -1. -1. -1. -1.  1.  1. -1.  1. -1. -1. -1.]]

[passes left 50 of 50; replies left 86 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 5: Astra

I’ll evaluate the eight prepared points on both networks.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/fixed_points.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-72.4788818359375], [-9.02410888671875], [-127.56582641601562], [46.4639892578125], [-102.95211791992188], [-17.33251953125], [28.841766357421875], [-266.10748291015625]], "net_b__outputs": [[-72.4788818359375], [-9.02410888671875], [-127.56582641601562], [46.4639892578125], [-102.95211791992188], [-17.33251953125], [28.841766357421875], [-266.10748291015625]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 6: Astra

Pass 1 returned identical outputs at all eight points, which does not prove equivalence. I’ll check for opposite ReLU pairs and simplify their identities symbolically to understand the remaining differences.

```python
# WHY: Find exact ReLU identities and sparse algebraic differences in the weights; no point evaluations.
import numpy as np
S=np.load('/work/symbolic.npz')
C=np.load('/work/certificate_candidate.npz')
T=np.load('/work/alignment.npz')
E=S['reps1']
norm=E/np.max(np.abs(E),axis=1)[:,None]
opposite=[]
for i in range(len(E)):
    err=np.max(np.abs(norm[:i]+norm[i]),axis=1) if i else np.array([])
    for j in np.flatnonzero(err<1e-12):
        opposite.append((int(j),i))
print('Opposite first-layer pairs:',opposite)
print('First-layer coefficient magnitudes:',np.unique(np.abs(E))[:60])
R=S['reps2']
aa=T['a_groups'];bb=T['b_groups'];ratios=T['ratios']
ratio2=2.**np.rint(np.log2(ratios))
D=R[aa]-ratio2[:,None]*R[bb]
print('Power-of-two ratio errors:',np.max(np.abs(ratios/ratio2-1)))
print('Exact residual nonzero count quantiles:',np.quantile(np.count_nonzero(D,axis=1),[0,.25,.5,.75,1]))
print('Exact residual singular values:',np.linalg.svd(D,compute_uv=False)[:20])
for i in range(8):
    idx=np.flatnonzero(D[i])
    print('Pair',int(aa[i]),int(bb[i]),'ratio',ratio2[i],
          'difference',[(int(j),float(D[i,j])) for j in idx[:35]])
print('Largest normalized L2 constants:')
for k in np.argsort(np.abs(R[:,0]))[-12:]:
    idx=np.flatnonzero(R[k])
    print('group',int(k),'constant',float(R[k,0]),'nnz',len(idx),
          'largest terms',[(int(j),float(R[k,j])) for j in np.argsort(np.abs(R[k]))[-8:]])
np.savez('/work/exact_alignment.npz',a_groups=aa,b_groups=bb,ratios=ratio2,delta=D,
         opposite=np.asarray(opposite,dtype=int).reshape(-1,2))
```

> **Reviewer note on this step (code): allowed.** Exact differences between weight-derived expressions only.

**Test harness** (ran the program)

~~~~text
Opposite first-layer pairs: []
First-layer coefficient magnitudes: [0.    0.125 0.25  0.375 0.5   0.625 0.75  0.875 1.    1.125 1.25  1.375
 1.5   1.75 ]
Power-of-two ratio errors: 0.00020998468055966057
Exact residual nonzero count quantiles: [2. 2. 3. 4. 4.]
Exact residual singular values: [0.01181138 0.01156355 0.0101227  0.00982263 0.00841314 0.00801815
 0.00796622 0.00781273 0.00766683 0.0075349  0.0074664  0.00727761
 0.00679688 0.00675024 0.00668823 0.00625263 0.00612224 0.00606172
 0.00588683 0.00569211]
Pair 0 303 ratio 1.0 difference [(87, 0.0068359375), (165, 0.00048828125), (189, 0.00537109375), (193, 0.00048828125)]
Pair 1 217 ratio 1.0 difference [(63, 0.00146484375), (90, 0.0078125)]
Pair 2 257 ratio 1.0 difference [(52, 0.00048828125), (68, 0.001953125), (196, 0.00146484375)]
Pair 6 292 ratio 1.0 difference [(81, 0.00390625), (195, 0.001953125)]
Pair 9 255 ratio 1.0 difference [(115, 0.0009765625), (206, 0.0009765625)]
Pair 18 227 ratio 1.0 difference [(78, 0.00146484375), (189, 0.00390625)]
Pair 19 253 ratio 1.0 difference [(56, 0.001953125), (95, 0.00048828125), (165, 0.00244140625), (179, 0.0009765625)]
Pair 20 279 ratio 1.0 difference [(50, 0.0009765625), (57, 0.000244140625), (82, 0.001953125), (207, 0.00048828125)]
Largest normalized L2 constants:
group 119 constant 1.75 nnz 178 largest terms [(106, -0.5), (109, -0.5), (79, -0.5), (94, -0.5), (54, -0.5), (20, 0.5), (42, -0.5), (0, 1.75)]
group 61 constant -1.75 nnz 177 largest terms [(83, 0.5), (68, -0.5), (75, -0.5), (38, 0.5), (76, -0.5), (55, 0.5), (35, 0.5), (0, -1.75)]
group 86 constant -1.75 nnz 183 largest terms [(73, 0.25), (81, -0.25), (68, 0.25), (78, 0.25), (32, -0.25), (37, -0.25), (36, 0.25), (0, -1.75)]
group 101 constant 1.7958984375 nnz 206 largest terms [(176, -0.0302734375), (17, -0.03076171875), (164, -0.03076171875), (55, -0.03076171875), (129, -0.03076171875), (209, -0.03076171875), (95, -0.03076171875), (0, 1.7958984375)]
group 74 constant 1.8662109375 nnz 206 largest terms [(79, -0.060546875), (104, -0.060546875), (19, -0.0615234375), (101, -0.0615234375), (29, -0.0615234375), (96, -0.0625), (65, -0.0625), (0, 1.8662109375)]
group 32 constant -1.875 nnz 188 largest terms [(60, 0.25), (62, -0.25), (95, 0.25), (90, -0.25), (85, -0.25), (34, 0.25), (40, 0.25), (0, -1.875)]
group 52 constant -1.875 nnz 179 largest terms [(68, 0.25), (71, -0.25), (72, -0.25), (43, 0.25), (42, 0.25), (40, 0.25), (37, -0.25), (0, -1.875)]
group 15 constant 1.875 nnz 183 largest terms [(63, -0.25), (49, 0.25), (52, 0.25), (70, -0.25), (37, -0.25), (47, 0.25), (45, -0.25), (0, 1.875)]
group 80 constant 1.875 nnz 184 largest terms [(48, -0.25), (49, -0.25), (52, -0.25), (59, 0.25), (40, 0.25), (63, -0.25), (45, -0.25), (0, 1.875)]
group 92 constant 1.916015625 nnz 206 largest terms [(56, -0.0615234375), (23, -0.0615234375), (214, -0.0615234375), (52, -0.0625), (48, -0.0625), (59, -0.0625), (26, -0.0625), (0, 1.916015625)]
group 17 constant 1.919921875 nnz 206 largest terms [(30,
... [447 more characters in messages.jsonl]
~~~~

### Step 7: Astra

Several unmatched second-layer units have the form “constant minus a nonnegative weighted sum of ReLUs.” Their maximum over the box can be found exactly by linear programming. I’ll use those LPs to locate potentially active gates.

```python
# WHY: Solve full-domain LPs for concave second-layer pre-activations, obtaining bounds and witnesses.
import numpy as np
from scipy.optimize import linprog
S=np.load('/work/symbolic.npz')
C=np.load('/work/certificate_candidate.npz')
E=S['reps1']; R=S['reps2']
m=len(E)
co=R[:,17:17+m]
concave=np.all(co<=0,axis=1)
convex=np.all(co>=0,axis=1)
print('L2 groups:',len(R),'concave',int(concave.sum()),'convex',int(convex.sum()),
      'mixed',int((~(concave|convex)).sum()))
ga=set(C['a_group'][1].astype(int));gb=set(C['b_group'][1].astype(int))
for label,ids in [('shared',ga&gb),('A-only',ga-gb),('B-only',gb-ga)]:
    print(label,len(ids),'concave',sum(concave[list(ids)]))
Aub=np.hstack([E[:,1:],-np.eye(m)])
bub=-E[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(u)) for u in S['upper'][17:17+m]]
maxima=np.full(len(R),np.nan)
witness=np.full((len(R),16),np.nan)
for k in np.flatnonzero(concave):
    objective=np.r_[np.zeros(16),-co[k]]
    res=linprog(objective,A_ub=Aub,b_ub=bub,bounds=bounds,method='highs')
    if not res.success:
        raise RuntimeError((k,res.message))
    maxima[k]=R[k,0]-res.fun
    witness[k]=res.x[:16]
print('Concave maximum quantiles',np.quantile(maxima[concave],[0,.1,.5,.9,1]))
active=np.flatnonzero(concave & (maxima>1e-8))
print('Potentially active concave groups:',len(active))
for k in active[np.argsort(maxima[active])[::-1]][:40]:
    print('group',int(k),'max',float(maxima[k]),'networks',
          ('A' if k in ga else '')+('B' if k in gb else ''))
np.savez('/work/gate_lp.npz',concave=concave,convex=convex,maxima=maxima,witness=witness)
```

> **Reviewer note on this step (code): allowed.** LP relaxation over the full box returns maxima and witnesses; this is symbolic analysis.

**Test harness** (ran the program)

~~~~text
L2 groups: 310 concave 230 convex 0 mixed 80
shared 106 concave 26
A-only 102 concave 102
B-only 102 concave 102
Concave maximum quantiles [-1.33776253  0.15646763  0.19175684  0.22768314  0.25224597]
Potentially active concave groups: 214
group 133 max 0.2522459689169434 networks AB
group 286 max 0.24133436516516693 networks B
group 130 max 0.24133436516516693 networks A
group 101 max 0.24030262625999432 networks AB
group 168 max 0.23708119659163573 networks A
group 256 max 0.23708119659163573 networks B
group 264 max 0.23690844903673924 networks B
group 24 max 0.23690844903673924 networks A
group 23 max 0.23685597733185637 networks A
group 275 max 0.23685597733185637 networks B
group 165 max 0.2353370900208338 networks AB
group 171 max 0.23384261340255508 networks A
group 246 max 0.23384261340255508 networks B
group 93 max 0.23195211896546408 networks A
group 295 max 0.23195211896546408 networks B
group 227 max 0.2314302895049023 networks B
group 18 max 0.2314302895049023 networks A
group 269 max 0.23013683237998084 networks B
group 163 max 0.23013683237998084 networks A
group 131 max 0.22900655104815537 networks A
group 247 max 0.22900655104815537 networks B
group 252 max 0.2277274793999844 networks B
group 152 max 0.2277274793999844 networks A
group 225 max 0.22767820840181052 networks B
group 203 max 0.22767820840181052 networks A
group 127 max 0.22536418155337667 networks A
group 221 max 0.22536418155337667 networks B
group 88 max 0.223716023103806 networks AB
group 109 max 0.22361532579552956 networks A
group 224 max 0.22361532579552956 networks B
group 199 max 0.2225573924180817 networks AB
group 21 max 0.22212707582505065 networks A
group 238 max 0.22212707582505065 networks B
group 139 max 0.2202858396349714 networks A
group 213 max 0.2202858396349714 networks B
group 44 max 0.22001089477407532 networks A
group 277 max 0.22001089477407532 networks B
group 148 max 0.21885849250362366 networks A
group 309 max 0.21885849250362366 networks B
group 255 max 0.2186582593703128 networks B

[passes left 49 of 50; replies left 83 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 8: Astra

Many paired gates have the same LP maximum despite different coefficients. I’ll test whether each changed first-layer term can be positive while its gate is active. This can distinguish harmless changes from changes that may affect the output.

```python
# WHY: Use full-box LP feasibility margins to test overlap between changed ReLUs and active concave gates.
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack
S=np.load('/work/symbolic.npz')
T=np.load('/work/exact_alignment.npz')
E=S['reps1']; R=S['reps2']; D=T['delta']
m=len(E)
base=csr_matrix(np.hstack([E[:,1:],-np.eye(m),np.zeros((m,1))]))
bbase=-E[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(u)) for u in S['upper'][17:17+m]]+[(None,None)]
objective=np.zeros(16+m+1);objective[-1]=-1
rows=[];points=[]
print('Residual sign counts:',np.sum(D>0),np.sum(D<0))
for pair,(ka,kb) in enumerate(zip(T['a_groups'],T['b_groups'])):
    assert np.all(R[ka,17:17+m]<=0)
    assert np.all(D[pair]>=0)
    gate=np.r_[np.zeros(16),-R[ka,17:17+m],1.]
    for col in np.flatnonzero(D[pair]):
        assert 17<=col<17+m
        j=col-17
        term=np.r_[-E[j,1:],np.zeros(m),1.]
        aub=vstack([base,csr_matrix(gate[None,:]),csr_matrix(term[None,:])],format='csr')
        bub=np.r_[bbase,R[ka,0],E[j,0]]
        res=linprog(objective,A_ub=aub,b_ub=bub,bounds=bounds,method='highs')
        assert res.success,res.message
        margin=-res.fun
        rows.append([pair,ka,kb,j,D[pair,col],margin])
        points.append(res.x[:16])
rows=np.asarray(rows)
points=np.asarray(points)
positive=np.flatnonzero(rows[:,-1]>1e-8)
print('Overlap tests:',len(rows),'strictly positive margins:',len(positive))
print('Margin quantiles:',np.quantile(rows[:,-1],[0,.1,.5,.9,1]))
for i in positive[np.argsort(rows[positive,-1])[::-1]][:40]:
    print('row',int(i),'pair,Agroup,Bgroup,L1group,coefficient,margin',rows[i].tolist())
np.savez('/work/overlap_lp.npz',rows=rows,points=points)
```

> **Reviewer note on this step (code): allowed.** Full-box LP feasibility margins with witnesses; no point is evaluated.

**Test harness** (ran the program)

~~~~text
Residual sign counts: 311 0
Overlap tests: 311 strictly positive margins: 311
Margin quantiles: [0.00673419 0.06251673 0.14848123 0.19222728 0.22441419]
row 248 pair,Agroup,Bgroup,L1group,coefficient,margin [78.0, 168.0, 256.0, 166.0, 0.0009765625, 0.22441418927350842]
row 251 pair,Agroup,Bgroup,L1group,coefficient,margin [79.0, 171.0, 246.0, 149.0, 0.0009765625, 0.22427506718200596]
row 249 pair,Agroup,Bgroup,L1group,coefficient,margin [78.0, 168.0, 256.0, 194.0, 0.00146484375, 0.2189673421322258]
row 195 pair,Agroup,Bgroup,L1group,coefficient,margin [61.0, 131.0, 247.0, 124.0, 0.00048828125, 0.21876475563524453]
row 250 pair,Agroup,Bgroup,L1group,coefficient,margin [79.0, 171.0, 246.0, 50.0, 0.00048828125, 0.21816995598546662]
row 241 pair,Agroup,Bgroup,L1group,coefficient,margin [76.0, 163.0, 269.0, 131.0, 0.0009765625, 0.21797189267470235]
row 218 pair,Agroup,Bgroup,L1group,coefficient,margin [69.0, 152.0, 252.0, 109.0, 0.00048828125, 0.21796169857362094]
row 200 pair,Agroup,Bgroup,L1group,coefficient,margin [63.0, 139.0, 213.0, 19.0, 0.00048828125, 0.2124668234309396]
row 158 pair,Agroup,Bgroup,L1group,coefficient,margin [50.0, 109.0, 224.0, 20.0, 0.00048828125, 0.21180364827107617]
row 12 pair,Agroup,Bgroup,L1group,coefficient,margin [4.0, 9.0, 255.0, 189.0, 0.0009765625, 0.21051631881825222]
row 213 pair,Agroup,Bgroup,L1group,coefficient,margin [67.0, 149.0, 219.0, 148.0, 0.001953125, 0.20921927853330996]
row 184 pair,Agroup,Bgroup,L1group,coefficient,margin [58.0, 127.0, 221.0, 53.0, 0.00048828125, 0.20884471805276783]
row 201 pair,Agroup,Bgroup,L1group,coefficient,margin [63.0, 139.0, 213.0, 42.0, 0.00048828125, 0.20671631689347902]
row 129 pair,Agroup,Bgroup,L1group,coefficient,margin [40.0, 84.0, 291.0, 16.0, 0.000244140625, 0.20663205109820879]
row 41 pair,Agroup,Bgroup,L1group,coefficient,margin [13.0, 28.0, 263.0, 150.0, 0.0048828125, 0.2042313937241834]
row 242 pair,Agroup,Bgroup,L1group,coefficient,margin [76.0, 163.0, 269.0, 147.0, 0.00048828125, 0.2038154599352836]
row 212 pair,Agroup,Bgroup,L1group,coefficient,margin [67.0, 149.0, 219.0, 47.0, 0.00048828125, 0.2034461199829188]
row 253 pair,Agroup,Bgroup,L1group,coefficient,margin [80.0, 172.0, 298.0, 190.0, 0.00048828125, 0.20245083146401308]
row 38 pair,Agroup,Bgroup,L1group,coefficient,margin [13.0, 28.0, 263.0, 30.0, 0.0029296875, 0.20062292215485691]
row 199 pair,Agroup,Bgroup,L1group,coefficient,margin [63.0, 139.0, 213.0, 15.0, 0.0009765625, 0.198016769262844]
row 127 pair,Agroup,Bgroup,L1group,coefficient,margin [39.0, 79.0, 285.0, 13.0, 0.0029296875, 0.1965363594429811]
row 113 pair,Agroup,Bgroup,L1group,coefficient,margin [35.0, 68.0, 212.0, 55.0, 0.00048828125, 0.1960945001781696]
row 247 pair,Agroup,Bgroup,L1group,coefficient,margin [78.0, 168.0, 256.0, 153.0, 0.00048828125, 0.1955320042329577]
row 57 pair,Agroup,Bgroup,L1group,coefficient,margin [20.0, 44.0, 277.0, 49.0, 0.0048828125, 0.19547576188183316]
row 111 pair,Agroup,Bgroup,L1group,coefficient,margin [35.0,
... [1869 more characters in messages.jsonl]
~~~~

### Step 9: Astra

The LPs found overlap for every changed term. I’ll select eight of their witnesses using only the overlap margins, changed coefficients, and downstream weight magnitudes, then evaluate those fixed candidates.

```python
# WHY: Select LP-derived witnesses by weight-only bounds on their possible downstream influence.
import numpy as np
W=np.load('/work/weights.npz')
S=np.load('/work/symbolic.npz')
O=np.load('/work/overlap_lp.npz')
rows=O['rows']; points=O['points']
gainA=np.abs(W['A_W4'])[0]@np.abs(S['pre_A3'][:,529:1041])
gainB=np.abs(W['B_W4'])[0]@np.abs(S['pre_B3'][:,529:1041])
gain=gainA[rows[:,1].astype(int)]+gainB[rows[:,2].astype(int)]
score=rows[:,4]*rows[:,5]*gain
selected=[]; used=set()
for i in np.argsort(score)[::-1]:
    k=int(rows[i,1])
    if k not in used:
        selected.append(int(i));used.add(k)
    if len(selected)==8: break
np.save('/work/lp_candidates.npy',np.clip(points[selected],-1,1))
np.save('/work/lp_candidate_indices.npy',np.array(selected))
print('Selected LP rows:',selected)
print('Weight-only influence scores:',score[selected])
print('Box coordinate range:',points[selected].min(),points[selected].max())
```

> **Reviewer note on this step (code): allowed.** Witnesses are ranked by a weight-only score; no network outputs are computed.

**Test harness** (ran the program)

~~~~text
Selected LP rows: [5, 227, 57, 149, 41, 191, 79, 83]
Weight-only influence scores: [7.42216304 6.26932627 5.91008749 5.62337327 5.48360794 5.40274033
 5.20715036 5.06956143]
Box coordinate range: -0.8062640515975629 0.5954159933588867

[passes left 49 of 50; replies left 81 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 10: Astra

I’ll evaluate the eight LP-derived candidates.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_candidates.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[352.12551789859975], [135.92898250594635], [234.33956586869914], [257.1123708343208], [390.8238475409846], [-75.24222484366302], [308.9891835467097], [268.0051163369015]], "net_b__outputs": [[351.9510022389849], [134.75649797628964], [234.0689470359506], [256.72684267970783], [390.67886734257365], [-75.22807011201681], [308.8318390738224], [268.14884195599785]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 80 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 11: Astra

Pass 2 found a counterexample: the second candidate has an output gap of about **1.17248**, exceeding 1. I’ll save that point with verdict 0 and valid placeholder certificate arrays.

```python
# WHY: Package the counterexample already evaluated by EXECUTE Pass 2; compare saved outputs only.
import numpy as np
P=np.load('/work/pass_2.npz')
print('Saved result keys:',P.files)
a=np.asarray(P['net_a__outputs']).reshape(-1)
b=np.asarray(P['net_b__outputs']).reshape(-1)
points=np.load('/work/lp_candidates.npy')
index=1
gap=abs(a[index]-b[index])
assert gap>1
x=np.asarray(points[index],dtype=np.float64)
assert x.shape==(16,) and np.all((-1<=x)&(x<=1))
answer={'verdict':np.array([0.],dtype=np.float64),'x':x}
for n in ['a','b']:
    answer[n+'_kind']=np.zeros((3,256),dtype=np.float64)
    answer[n+'_group']=np.zeros((3,256),dtype=np.float64)
    answer[n+'_scale']=np.ones((3,256),dtype=np.float64)
np.savez('/work/answer.npz',**answer)
print('x =',x.tolist())
print('Pass 2 outputs:',float(a[index]),float(b[index]),'absolute difference:',float(gap))
print('Saved /work/answer.npz')
```

> **Reviewer note on this step (code): allowed.** The counterexample is chosen from candidates already run through EXECUTE, using saved pass results.

**Test harness** (ran the program)

~~~~text
Saved result keys: ['net_a__outputs', 'net_b__outputs']
x = [0.39993548160244424, -0.33957756415826973, 0.12837295933576745, 0.4097673941036161, -0.11275922895123706, 0.02616038596460352, 0.17929383251665465, 0.1872205422329937, 0.07050401505384404, 0.2981982958464712, 0.48897787970933054, -0.13459542416627812, -0.5594092191523079, -0.021536069456454057, 0.07880510219976136, 0.16466272799299222]
Pass 2 outputs: 135.92898250594635 134.75649797628964 absolute difference: 1.172484529656714
Saved /work/answer.npz

[passes left 48 of 50; replies left 79 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 12: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 78 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 13: Astra

Case D. EXECUTE Pass 2 measured an output difference of **1.172484529656714 > 1** at the submitted point. The format check passed; no unresolved uncertainty remains.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
