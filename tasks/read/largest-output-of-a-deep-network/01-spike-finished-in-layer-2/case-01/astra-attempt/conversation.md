# Conversation: Find a network's largest output (spike finished in layer 2), case 01

| | |
|---|---|
| Task | [Find a network's largest output](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 8 |
| Test runs used | 1 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver grouped proportional rows (affine plus bias) in each layer and worked back from the output in exact rationals. Groups whose output coefficients cancel became affine pass-throughs, and nonnegative single rows became identities, leaving an affine function of x plus 17/4·relu(2 − Σ w_i|a_i·x + b_i|) from one layer-2 unit over 12 layer-1 hyperplanes. It solved the global LP of this concave piecewise-linear form plus the affine part over the box, then got the exact maximiser by solving A x = −b. It certified optimality with an exact dual (|v_i| ≤ αw_i), compared against the affine-only baseline maximum, and submitted M = 299579/32768.

**Rule check (followed the rules):** The solver reduced the network symbolically from the weights, then solved and certified the maximum with a global LP over the box. The only network evaluation was EXECUTE pass 1.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for algebraic structure, then use domain-wide bounds or exact optimization to find and certify a maximizer.

```python
# WHY: Inspect weight tensors and solver availability without evaluating the network.
import numpy as np
import scipy
from scipy.optimize import milp, linprog
print("scipy", scipy.__version__)
print("W type", type(W))
for k in range(1, 8):
    A = W[f"W{k}"]
    b = W[f"b{k}"]
    vals, counts = np.unique(A, return_counts=True)
    print(f"layer {k}: shape={A.shape}, nonzero={np.count_nonzero(A)}, range=({A.min()},{A.max()}), rank={np.linalg.matrix_rank(A)}")
    print("  weights", list(zip(vals, counts))[:100], "unique", len(vals))
    print("  bias", b)
    print("  row nnz", np.count_nonzero(A, axis=1))
np.savez("/work/source_weights.npz", **{n: W[n] for k in range(1,8) for n in (f"W{k}", f"b{k}")})
```

> **Reviewer note on this step (code): allowed.** This block only inspects weight values, ranks and biases; it runs no input through the network.

**Test harness** (ran the program)

~~~~text
scipy 1.18.1
W type <class 'dict'>
layer 1: shape=(64, 12), nonzero=758, range=(-16.0,16.0), rank=12
  weights [(np.float64(-16.0), np.int64(1)), (np.float64(-11.5), np.int64(1)), (np.float64(-9.75), np.int64(1)), (np.float64(-9.5), np.int64(2)), (np.float64(-8.25), np.int64(2)), (np.float64(-7.375), np.int64(1)), (np.float64(-6.5), np.int64(1)), (np.float64(-6.0), np.int64(2)), (np.float64(-5.75), np.int64(1)), (np.float64(-5.625), np.int64(1)), (np.float64(-5.0), np.int64(1)), (np.float64(-4.75), np.int64(1)), (np.float64(-4.375), np.int64(3)), (np.float64(-4.25), np.int64(3)), (np.float64(-4.125), np.int64(1)), (np.float64(-4.0), np.int64(3)), (np.float64(-3.875), np.int64(1)), (np.float64(-3.75), np.int64(2)), (np.float64(-3.5), np.int64(5)), (np.float64(-3.375), np.int64(2)), (np.float64(-3.25), np.int64(5)), (np.float64(-3.125), np.int64(1)), (np.float64(-3.0625), np.int64(3)), (np.float64(-3.0), np.int64(3)), (np.float64(-2.9375), np.int64(2)), (np.float64(-2.875), np.int64(1)), (np.float64(-2.8125), np.int64(2)), (np.float64(-2.75), np.int64(7)), (np.float64(-2.625), np.int64(3)), (np.float64(-2.5), np.int64(7)), (np.float64(-2.4375), np.int64(2)), (np.float64(-2.375), np.int64(4)), (np.float64(-2.3125), np.int64(1)), (np.float64(-2.25), np.int64(11)), (np.float64(-2.1875), np.int64(1)), (np.float64(-2.125), np.int64(1)), (np.float64(-2.0), np.int64(11)), (np.float64(-1.875), np.int64(6)), (np.float64(-1.8125), np.int64(1)), (np.float64(-1.75), np.int64(14)), (np.float64(-1.6875), np.int64(2)), (np.float64(-1.625), np.int64(7)), (np.float64(-1.5625), np.int64(2)), (np.float64(-1.5), np.int64(10)), (np.float64(-1.4375), np.int64(1)), (np.float64(-1.375), np.int64(5)), (np.float64(-1.3125), np.int64(2)), (np.float64(-1.25), np.int64(13)), (np.float64(-1.1875), np.int64(1)), (np.float64(-1.125), np.int64(6)), (np.float64(-1.0625), np.int64(1)), (np.float64(-1.0), np.int64(11)), (np.float64(-0.9375), np.int64(6)), (np.float64(-0.875), np.int64(6)), (np.float64(-0.8125), np.int64(3)), (np.float64(-0.75), np.int64(22)), (np.float64(-0.6875), np.int64(3)), (np.float64(-0.625), np.int64(11)), (np.float64(-0.5625), np.int64(7)), (np.float64(-0.5), np.int64(30)), (np.float64(-0.4375), np.int64(15)), (np.float64(-0.375), np.int64(13)), (np.float64(-0.3125), np.int64(10)), (np.float64(-0.25), np.int64(27)), (np.float64(-0.1875), np.int64(14)), (np.float64(-0.125), np.int64(20)), (np.float64(-0.0625), np.int64(9)), (np.float64(-0.0), np.int64(10)), (np.float64(0.0625), np.int64(14)), (np.float64(0.125), np.int64(19)), (np.float64(0.1875), np.int64(15)), (np.float64(0.25), np.int64(22)), (np.float64(0.3125), np.int64(9)), (np.float64(0.375), np.int64(15)), (np.float64(0.4375), np.int64(8)), (np.float64(0.5), np.int64(29)), (np.float64(0.5625), np.int64(5)), (np.float64(0.625), np.int64(9)), (np.float64(0.6875), np.int64(2)), (np.float64(0.75), np.int64(16)), (np.float64(0.8125), np.int64(4)), (np.float64(0.875), np.int64(10)), (np.float64(0.9375), np.i
... [17109 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The repeated, oppositely scaled rows suggest many ReLU terms may cancel algebraically. I’ll group proportional affine rows and inspect their output contributions.

```python
# WHY: Identify exact proportional affine rows and their output coefficients using weights only.
import numpy as np, pickle
W = np.load("/work/source_weights.npz")
groups = {}
for k in range(1,7):
    A = np.column_stack((W[f"W{k}"], W[f"b{k}"]))
    found = {}
    for i, row in enumerate(A):
        nz = np.flatnonzero(row)
        scale = row[nz[0]] if len(nz) else 1.0
        key = tuple(row/scale)
        found.setdefault(key, []).append((i, float(scale)))
    groups[k] = [(np.array(key), members) for key, members in found.items()]
    print("Layer", k, "groups", len(found))
    for j, (key, members) in enumerate(groups[k]):
        print(" ",j, members, "affine nnz",np.count_nonzero(key))
print("W7", W["W7"])
print("b7", W["b7"])
c = W["W7"][0]
print("Output contribution per layer-6 proportional group:")
for j,(row,members) in enumerate(groups[6]):
    pos=sum(c[i]*s for i,s in members if s>0)
    neg=sum(c[i]*(-s) for i,s in members if s<0)
    print(j,"pos",pos,"neg",neg,"sum",pos+neg)
with open("/work/groups.pkl","wb") as f: pickle.dump(groups,f)
```

> **Reviewer note on this step (code): allowed.** This block groups proportional weight rows and combines them with output weights; it uses weights only.

**Test harness** (ran the program)

~~~~text
Layer 1 groups 26
  0 [(0, 0.3125), (42, 1.25), (62, -0.625)] affine nnz 13
  1 [(1, 0.375), (3, -0.75)] affine nnz 13
  2 [(2, -1.0), (9, 0.25), (40, 1.0)] affine nnz 13
  3 [(4, -0.25), (7, 1.0), (23, 0.5)] affine nnz 13
  4 [(5, 1.25), (30, -1.25)] affine nnz 13
  5 [(6, -1.25), (13, -0.3125), (38, 1.25)] affine nnz 13
  6 [(8, 0.375), (10, -0.375), (61, 0.75)] affine nnz 13
  7 [(11, 0.75), (52, -0.375)] affine nnz 13
  8 [(12, 0.0625), (36, -0.0625)] affine nnz 13
  9 [(14, 0.125), (16, -0.0625), (28, -0.125)] affine nnz 11
  10 [(15, -0.5), (49, 0.5)] affine nnz 13
  11 [(17, 1.25), (39, 0.3125), (47, -0.625)] affine nnz 13
  12 [(18, -0.1875), (26, -0.375), (51, 0.375)] affine nnz 13
  13 [(19, -0.75), (32, 0.75), (44, -0.75)] affine nnz 13
  14 [(20, 1.75), (45, -3.5)] affine nnz 13
  15 [(21, 1.75), (50, -1.75)] affine nnz 11
  16 [(22, -0.3125), (33, 1.25), (59, -1.25)] affine nnz 13
  17 [(24, -0.9375), (25, 1.875), (27, 0.9375)] affine nnz 13
  18 [(29, -0.625), (58, 0.3125)] affine nnz 13
  19 [(31, 0.0625), (37, -0.125)] affine nnz 13
  20 [(34, 0.4375), (35, -0.4375)] affine nnz 13
  21 [(41, -1.75), (43, 0.4375)] affine nnz 13
  22 [(46, 0.125), (48, -0.25)] affine nnz 13
  23 [(53, -0.75), (54, 0.1875), (60, -0.1875)] affine nnz 13
  24 [(55, 0.4375), (63, -0.875)] affine nnz 13
  25 [(56, 0.0625), (57, -0.25)] affine nnz 13
Layer 2 groups 23
  0 [(0, 11.0), (15, -22.0), (55, 22.0)] affine nnz 47
  1 [(1, 6.0), (5, 12.0), (42, -12.0)] affine nnz 47
  2 [(2, 4.0), (36, 4.0), (49, -16.0)] affine nnz 47
  3 [(3, 1.0), (9, -0.5), (18, -1.0)] affine nnz 42
  4 [(4, -4.0), (11, 2.0), (59, -1.0)] affine nnz 38
  5 [(6, 18.0), (23, -36.0), (26, 36.0)] affine nnz 49
  6 [(7, 2.0), (21, -1.0), (50, 2.0)] affine nnz 37
  7 [(8, 10.0), (22, -10.0), (38, -5.0)] affine nnz 48
  8 [(10, -8.0), (17, 16.0)] affine nnz 53
  9 [(12, -12.0), (31, -6.0), (43, 12.0)] affine nnz 54
  10 [(13, 4.0), (16, -2.0), (40, -1.0)] affine nnz 43
  11 [(14, -6.0), (20, 12.0), (60, 3.0)] affine nnz 46
  12 [(19, 2.0), (27, -4.0), (56, 2.0)] affine nnz 46
  13 [(24, 4.0), (32, -4.0), (48, 4.0)] affine nnz 42
  14 [(25, 12.0), (29, -6.0)] affine nnz 44
  15 [(28, -16.0), (34, 4.0), (53, -4.0)] affine nnz 47
  16 [(30, -0.5), (54, 1.0), (62, -0.5)] affine nnz 45
  17 [(33, 20.0), (41, -10.0), (52, 20.0)] affine nnz 39
  18 [(35, 8.0), (44, -8.0), (46, -4.0)] affine nnz 30
  19 [(37, -2.0), (39, 1.0), (51, 1.0)] affine nnz 44
  20 [(45, -8.0), (57, 16.0), (63, -16.0)] affine nnz 42
  21 [(47, -224.0)] affine nnz 36
  22 [(58, 5.0), (61, -10.0)] affine nnz 43
Layer 3 groups 22
  0 [(0, 5.0), (33, -20.0), (54, -5.0)] affine nnz 38
  1 [(1, -4.0), (10, -1.0), (40, 1.0)] affine nnz 41
  2 [(2, -1.0), (48, 4.0), (50, 2.0)] affine nnz 45
  3 [(3, 9.0), (17, 18.0), (47, -9.0)] affine nnz 42
  4 [(4, -22.0), (7, 22.0), (61, -44.0)] affine nnz 46
  5 [(5, 4.0), (52, -2.0), (58, 8.0)] affine nnz 45
  6 [(6, 12.0), (29, -6.0), (36, -3.0)] affine nnz 42
  7 [(8, 12.0), (14, -6.0)
... [6090 more characters in messages.jsonl]
~~~~

### Step 3: Astra

All paired layer-6 terms cancel to linear expressions; the remaining singleton is a nonnegative pass-through. I’ll carry these identities backward using exact rational arithmetic.

```python
# WHY: Derive a symbolic input-level formula by exact ReLU cancellation, not pointwise evaluation.
import numpy as np, sympy as sp, pickle
W = np.load("/work/source_weights.npz")
with open("/work/groups.pkl","rb") as f: groups=pickle.load(f)
def rat(x): return sp.Rational(float(x))
c = [rat(v) for v in W["W7"][0]]
constant = rat(W["b7"][0])
residuals=[]
for k in range(6,0,-1):
    A=W[f"W{k}"]; b=W[f"b{k}"]
    prev=[sp.S(0)]*A.shape[1]
    print("Processing layer", k)
    for j,(_,members) in enumerate(groups[k]):
        i0=members[0][0]
        a=[rat(v) for v in A[i0]]
        d=rat(b[i0])
        pivot=np.flatnonzero(np.r_[A[i0],b[i0]])[0]
        ref=rat(np.r_[A[i0],b[i0]][pivot])
        scales=[(i,rat(np.r_[A[i],b[i]][pivot])/ref) for i,_ in members]
        for i,s in scales:
            assert all(rat(v)==s*t for v,t in zip(A[i],a))
            assert rat(b[i])==s*d
        pos=sum((c[i]*s for i,s in scales if s>0),sp.S(0))
        neg=sum((c[i]*(-s) for i,s in scales if s<0),sp.S(0))
        if pos+neg==0:
            coef=pos
        elif k>1 and all(t>=0 for t in a) and d>=0:
            # Nonnegative previous-layer variables make this ReLU an identity.
            coef=pos
            assert neg==0
            print("  nonnegative pass-through",i0,"coefficient",coef)
        else:
            print("  nonlinear remainder",j,"rows",scales,"pos",pos,"neg",neg)
            residuals.append(dict(layer=k,row=i0,positive=pos,negative=neg,a=a,b=d))
            continue
        prev=[u+coef*v for u,v in zip(prev,a)]
        constant+=coef*d
    c=prev
    print("  surviving affine nnz",sum(v!=0 for v in c),"constant",constant)
print("Input affine coefficients:",c)
print("Constant:",constant)
for r in residuals:
    print("Remainder layer",r["layer"],"row",r["row"],"positive",r["positive"],"negative",r["negative"],"bias",r["b"])
    print("row",r["a"])
with open("/work/derived_exact.pkl","wb") as f:
    pickle.dump(dict(c=c,constant=constant,residuals=residuals),f)
```

> **Reviewer note on this step (code): allowed.** This is exact rational algebraic reduction of the network over the whole domain; no specific input is evaluated.

**Test harness** (ran the program)

~~~~text
Processing layer 6
  nonnegative pass-through 10 coefficient 1
  surviving affine nnz 64 constant 143963/32768
Processing layer 5
  nonnegative pass-through 33 coefficient 1/2
  surviving affine nnz 64 constant 6453945/32768
Processing layer 4
  nonnegative pass-through 33 coefficient 1/2
  surviving affine nnz 64 constant -59744705/32768
Processing layer 3
  nonnegative pass-through 31 coefficient 1
  surviving affine nnz 64 constant 144565573/32768
Processing layer 2
  nonlinear remainder 21 rows [(47, 1)] pos 17/4 neg 0
  surviving affine nnz 64 constant -10175616425/32768
Processing layer 1
  surviving affine nnz 12 constant 29103/32768
Input affine coefficients: [-147/512, 17/128, 29/256, -199/512, 151/256, -119/512, 225/512, 35/128, 1/16, 179/256, -501/512, 53/512]
Constant: 29103/32768
Remainder layer 2 row 47 positive 17/4 negative 0 bias 2
row [0, -224, 0, -112, -192, -40, 1, -24, -80, 0, -160, 0, 0, -4, 0, 0, 6, 0, -192, 4, -96, 0, -64, -48, -112, -28, -32, -56, -3, -112, -40, -224, 0, -64, 0, 0, 0, -112, 0, 0, 0, -32, 0, -128, -4, -48, 0, 0, 0, 0, 0, -128, 0, 0, 0, -128, 0, 0, -224, -48, 0, -40, 0, -64]

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

The exact reduction is an affine function plus \(17/4\) times one ReLU from layer 2. I’ll express that ReLU’s argument in terms of input-level absolute values to see whether its maximum reduces to an LP.

```python
# WHY: Rewrite the remaining symbolic ReLU argument as affine terms plus absolute values.
import numpy as np, sympy as sp, pickle
W=np.load("/work/source_weights.npz")
with open("/work/groups.pkl","rb") as f: groups=pickle.load(f)
with open("/work/derived_exact.pkl","rb") as f: d=pickle.load(f)
assert len(d["residuals"])==1
r=d["residuals"][0]
assert r["layer"]==2 and r["negative"]==0
qlinear=[sp.S(0)]*12
qconst=r["b"]
abs_terms=[]
def rat(x): return sp.Rational(float(x))
for j,(_,members) in enumerate(groups[1]):
    i0=members[0][0]
    a=[rat(v) for v in W["W1"][i0]]
    b=rat(W["b1"][i0])
    pidx=np.flatnonzero(np.r_[W["W1"][i0],W["b1"][i0]])[0]
    pivot=rat(np.r_[W["W1"][i0],W["b1"][i0]][pidx])
    scales=[(i,rat(np.r_[W["W1"][i],W["b1"][i]][pidx])/pivot) for i,_ in members]
    p=sum((r["a"][i]*s for i,s in scales if s>0),sp.S(0))
    n=sum((r["a"][i]*(-s) for i,s in scales if s<0),sp.S(0))
    linear=(p-n)/2
    absolute=(p+n)/2
    qlinear=[u+linear*v for u,v in zip(qlinear,a)]
    qconst+=linear*b
    if absolute:
        abs_terms.append(dict(a=a,b=b,coefficient=absolute,group=j))
        print("absolute term group",j,"coefficient",absolute,"a",a,"b",b)
print("q affine coefficients:",qlinear)
print("q constant:",qconst)
print("number of absolute terms",len(abs_terms))
print("all absolute coefficients negative:",all(t["coefficient"]<0 for t in abs_terms))
d.update(qlinear=qlinear,qconst=qconst,abs_terms=abs_terms,alpha=r["positive"])
with open("/work/formula.pkl","wb") as f: pickle.dump(d,f)
print("Baseline global maximum:",d["constant"]+sum(abs(v) for v in d["c"]))
```

> **Reviewer note on this step (code): allowed.** This rewrites the remaining ReLU argument symbolically as affine terms plus absolute values, using weights only.

**Test harness** (ran the program)

~~~~text
absolute term group 1 coefficient -224 a [3/8, 27/16, -3/16, 1/2, -7/16, 3/8, 35/16, -3/4, 5/8, 1/4, -47/16, -1/4] b 811/512
absolute term group 3 coefficient -192 a [-1/4, -25/16, -21/8, -9/16, 1/2, -11/16, 7/16, 11/16, 3/8, -49/16, 33/16, 1/8] b -339/512
absolute term group 4 coefficient -40 a [5/4, 16, -6, 9/4, 23/4, -13/2, -13/4, 2, -9/4, -2, -9/4, -4] b 617/128
absolute term group 6 coefficient -160 a [3/8, -11/8, 13/16, 5/8, -5/2, 15/8, 47/16, -15/16, 13/8, 3/16, -35/16, 11/4] b 251/1024
absolute term group 12 coefficient -256 a [-3/16, 7/8, 3/16, -11/16, 7/4, 1/2, -45/16, -9/16, -13/8, 15/16, 35/16, -13/16] b 1365/1024
absolute term group 14 coefficient -96 a [7/4, -31/8, 5/4, 17/8, -7/2, 5/4, -3/4, -17/4, -3/2, -23/8, 5/4, -15/8] b -2493/512
absolute term group 16 coefficient -256 a [-5/16, -7/16, -3/16, -39/16, 3/2, -19/8, -15/16, 3/4, 1, -1/8, 17/16, -15/16] b -579/1024
absolute term group 17 coefficient -112 a [-15/16, -5/8, 5/16, -5/8, -39/16, 1/2, 27/16, -15/16, 19/8, 1/2, -7/16, 5/8] b 1185/512
absolute term group 18 coefficient -112 a [-5/8, -9/8, 1, 9/8, -1, 11/4, -1/8, 25/8, 1/2, 1, -1/8, 15/4] b -161/512
absolute term group 19 coefficient -224 a [1/16, 25/16, 3/2, -7/4, 7/4, -37/16, -3/4, 9/8, 11/16, -7/16, -9/16, -13/16] b -1421/1024
absolute term group 21 coefficient -32 a [-7/4, 15/4, 17/4, 1, 9/4, 11/4, -23/2, -5/2, -19/2, 17/2, -3/4, -33/4] b 621/256
absolute term group 24 coefficient -128 a [7/16, 2, -45/16, 19/16, 1/4, -21/8, 19/16, 59/16, 5/16, 3/4, -19/16, 13/16] b -187/1024
q affine coefficients: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
q constant: 2
number of absolute terms 12
all absolute coefficients negative: True
Baseline global maximum: 170031/32768

[passes left 50 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

The remaining argument is \(2-\sum_{i=1}^{12}w_i|a_i^\top x+b_i|\), with all \(w_i>0\). Thus the global maximum is the larger of an affine box maximum and a concave piecewise-linear maximum. I’ll solve the latter by LP and verify an exact certificate.

```python
# WHY: Solve a global LP over the entire box and certify its optimum with exact rational dual bounds.
import numpy as np, sympy as sp, pickle
from scipy.optimize import linprog
with open("/work/formula.pkl","rb") as f: d=pickle.load(f)
A=sp.Matrix([t["a"] for t in d["abs_terms"]])
b=sp.Matrix([t["b"] for t in d["abs_terms"]])
w=sp.Matrix([-t["coefficient"] for t in d["abs_terms"]])
c=sp.Matrix(d["c"])
alpha=d["alpha"]
assert all(v==0 for v in d["qlinear"])
assert A.det()!=0
Af=np.array(A,dtype=float)
bf=np.array(b,dtype=float).ravel()
wf=np.array(w,dtype=float).ravel()
cf=np.array(c,dtype=float).ravel()
obj=np.r_[-cf, float(alpha)*wf]
aub=np.vstack([np.column_stack([Af,-np.eye(12)]),
               np.column_stack([-Af,-np.eye(12)])])
bub=np.r_[-bf,bf]
lp=linprog(obj,A_ub=aub,b_ub=bub,bounds=[(-1,1)]*12+[(0,None)]*12,
           method="highs",options={"dual_feasibility_tolerance":1e-9,
                                  "primal_feasibility_tolerance":1e-9})
assert lp.success,lp.message
print("Global LP:",lp.message)
print("LP optimum:",float(d["constant"]+alpha*d["qconst"])-lp.fun)
print("LP witness:",lp.x[:12])

# Exact primal/dual certificate: x0 solves A*x0=-b, A.T*v=c,
# and |v_i| <= alpha*w_i bounds every affine perturbation by its L1 penalty.
x0=A.inv()*(-b)
v=A.T.inv()*c
assert A*x0 == -b
assert A.T*v == c
assert all(-1<=xi<=1 for xi in x0)
slack=[alpha*wi-abs(vi) for wi,vi in zip(w,v)]
assert all(si>=0 for si in slack)
peak_bound=d["constant"]-(v.T*b)[0]+alpha*d["qconst"]
baseline_bound=d["constant"]+sum(abs(ci) for ci in c)
assert peak_bound>baseline_bound
print("Exact box witness:",list(x0))
print("Exact dual minimum slack:",min(slack))
print("Dual maximum |v_i|/(alpha*w_i):",float(max(abs(vi)/(alpha*wi) for wi,vi in zip(w,v))))
print("Certified peak maximum:",peak_bound,"=",float(peak_bound))
print("Certified baseline maximum:",baseline_bound,"=",float(baseline_bound))
maximiser=np.array(x0,dtype=np.float64).ravel()
maximum=np.array([float(peak_bound)],dtype=np.float64)
np.savez("/work/answer.npz",maximiser=maximiser,maximum=maximum)
np.save("/work/witness.npy",maximiser.reshape(1,12))
with open("/work/certificate.pkl","wb") as f:
    pickle.dump(dict(x=x0,dual=v,slack=slack,maximum=peak_bound,
                     baseline=baseline_bound,lp_result=lp),f)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** A global LP over the full box gives the optimum, witness and an exact dual certificate; this is not pointwise execution or fitting.

**Test harness** (ran the program)

~~~~text
Global LP: Optimization terminated successfully. (HiGHS Status 7: Optimal)
LP optimum: 9.142425537109375
LP witness: [ 0.46875  -0.828125  0.578125  0.6875    0.234375 -0.796875 -0.4375
  0.171875 -0.125    -0.53125  -0.390625  0.1875  ]
Exact box witness: [15/32, -53/64, 37/64, 11/16, 15/64, -51/64, -7/16, 11/64, -1/8, -17/32, -25/64, 3/16]
Exact dual minimum slack: 1634182427/12021632
Dual maximum |v_i|/(alpha*w_i): 0.0008155904648697073
Certified peak maximum: 299579/32768 = 9.142425537109375
Certified baseline maximum: 170031/32768 = 5.188934326171875
Saved /work/answer.npz

[passes left 50 of 50; replies left 85 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 6: Astra

The LP and exact rational certificate give \(M=299579/32768=9.142425537109375\). I’ll use EXECUTE to check float64 evaluation at the certified maximizer.

```execute
{"networks":["source"],"inputs":"/work/witness.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 1 inputs x 1 networks = 1 samples.
{"source__outputs": [[9.142425537109375]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 7: Astra

EXECUTE pass 1 returned exactly the certified maximum. I’ll check the submission format next.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 83 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 8: Astra

\(M=9.142425537109375\), attained at
\[
x=\frac1{64}(30,-53,37,44,15,-51,-28,11,-8,-34,-25,12).
\]

The global LP and exact rational certificate establish optimality. EXECUTE pass 1 matched \(M\) exactly; CHECK passed. No remaining uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
