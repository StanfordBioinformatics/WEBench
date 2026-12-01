# Conversation: Find a network's largest output (spike finished in layer 3), case 02

| | |
|---|---|
| Task | [Find a network's largest output](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 10 |
| Test runs used | 1 of 50 |
| Thinking time | 8 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver symbolically collapsed the network in exact rationals, merging proportional rows into shared nodes and using relu(z)-relu(-z)=z to carry affine functions through layers (replies 3-4). It then bounded remaining preactivations by LP and solved a MILP over the reduced network (reply 5). Finally it wrote the surviving peak term as a cap minus weighted |affine| terms, solved the linear system of 12 vanishing conditions exactly for the centre, built an LP dual certificate for M=372743/32768, and proved the decoy terms negative (replies 6-7).

**Rule check (followed the rules):** All computations were weight-only symbolic simplification, LP/MILP over the full box, and exact certificates. The output was checked only through EXECUTE.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for structure, then use weight analysis or optimization over the full box to find a global maximiser.

```python
# WHY: Inspect weight tensors and sparsity without evaluating the network at any input.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    A, b = W[f"W{k}"], W[f"b{k}"]
    print(k, A.shape, "nonzero", np.count_nonzero(A), "range", (A.min(), A.max()),
          "bias range", (b.min(), b.max()))
    print("row nnz", np.count_nonzero(A, axis=1))
np.savez("/work/source_weights.npz", **{k: W[k] for k in W.keys()})
```

> **Reviewer note on this step (code): allowed.** Only inspects weight statistics.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4', 'W5', 'b5', 'W6', 'b6', 'W7', 'b7']
1 (64, 12) nonzero 723 range (np.float64(-10.75), np.float64(10.5)) bias range (np.float64(-13.58984375), np.float64(13.58984375))
row nnz [12 12 12 12 11 10 12 12 10  8 11 12 12 12 12 12 10 10 12 10 12 12 12  8
 12 12 11 12 11 10 12  8 11 12 10 12 10 12 12 12 10 12 10 12 12 12 11 12
 12 11 12 10 12 11 12 12 12 12 10 12 12 11 12 12]
2 (64, 64) nonzero 2891 range (np.float64(-80.0), np.float64(60.0)) bias range (np.float64(-33.4921875), np.float64(33.4921875))
row nnz [48 51 48 47 53 51 40 45 42 43 47 41 44 51 39 48 42 49 51 42 26 47 45 45
 15 45 43 43 45 46 50 50 46 51 42 52 53 41 52 48 45 47 41 56 41 43 45 43
 49 53 45 45 40 41 56 46 50 48 42 39 39 44 47 39]
3 (64, 64) nonzero 2643 range (np.float64(-192.0), np.float64(48.0)) bias range (np.float64(-92.203125), np.float64(92.203125))
row nnz [36 36 41 41 36 35 43 48 48 41 43 39 54 54 50 35 37 55 55 41 39 48 54 39
 50 43 41 39 45 45 47 35 43 39 43 43 18 47 26 45 45 39 14 43 45 55 37 48
 41 35 37 47 43 35 48 12 50 48 35 50 43 50 45  1]
4 (64, 64) nonzero 2648 range (np.float64(-48.0), np.float64(48.0)) bias range (np.float64(-64.71875), np.float64(53.9609375))
row nnz [43 46 41 47 52 44 44 44 43 38 45 37 47 32 35 32 38 40 40 43 40 37 38 44
 44 43 41 38 44 38 52 40 52 45 46 40 45 35 47 38 44 45 35 40 37 32 43 44
 45 46  5 38 44 43 44 44 45 38 45 41 38 45 44 45]
5 (64, 64) nonzero 2833 range (np.float64(-60.0), np.float64(76.0)) bias range (np.float64(-91.984375), np.float64(161.59765625))
row nnz [35 35 49 40 41 47 44 46 39 45 39 40 47 40 51 51 46 46 41 51 47 50 53 46
 41 46 53 49 40 35 41 50 44 50 43 46 49 53 39 48 41 41 47 46 44 48 49 46
 43 40 47 44 49 49 48 46  1 43 44 40 47 45 44 45]
6 (64, 64) nonzero 2920 range (np.float64(-32.0), np.float64(36.0)) bias range (np.float64(-42.40234375), np.float64(37.3671875))
row nnz [49 49 41 47 56 52 47 45 47 41 48 45 42 50 52 50 42 50 47 48 49 42 47 52
 42 41 49 50 41 44 41 42 41 50 41 47 47 56 41 45 42 44  1 41 45 45 47 52
 41 48 41 44 49 45 44 41 44 44 49 47 50 52 56 52]
7 (1, 64) nonzero 64 range (np.float64(-0.25), np.float64(2.0)) bias range (np.float64(-0.125), np.float64(-0.125))
row nnz [64]

[passes left 50 of 50; replies left 89 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 2: Astra

The dense matrices may contain paired ReLU units whose difference is linear. I’ll check for proportional rows and identify units outside those pairs.

```python
# WHY: Detect algebraic row relationships that can simplify the network exactly, without evaluating inputs.
import numpy as np
D = np.load("/work/source_weights.npz")
for k in range(1,7):
    A = np.column_stack((D[f"W{k}"], D[f"b{k}"]))
    groups = {}
    for i, row in enumerate(A):
        nz = np.flatnonzero(row)
        scale = row[nz[0]] if len(nz) else 1.
        key = tuple(row/scale)
        groups.setdefault(key, []).append((i, float(scale)))
    print("\nLAYER", k, "rank", np.linalg.matrix_rank(A), "proportional groups", len(groups))
    print(list(groups.values()))
    if k == 1:
        for members in groups.values():
            i = members[0][0]
            print(i, A[i].tolist())
print("OUTPUT", D["W7"].tolist(), D["b7"])
```

> **Reviewer note on this step (code): allowed.** Groups proportional weight rows; no input is evaluated.

**Test harness** (ran the program)

~~~~text

LAYER 1 rank 13 proportional groups 22
[[(0, 0.5), (2, -0.25), (47, -0.125)], [(1, 1.625), (20, 1.625), (56, -3.25)], [(3, 1.0), (37, -0.25), (52, 1.0)], [(4, 0.9375), (26, -1.875), (28, -0.9375)], [(5, 0.25), (8, -0.5), (17, -1.0)], [(6, -1.75), (13, 0.4375), (27, -0.875)], [(7, 0.5), (14, 0.5), (25, -0.125)], [(9, -0.0625), (23, 0.125), (31, -0.125)], [(10, 1.0), (32, 1.0), (49, -1.0)], [(11, 1.9375), (15, -7.75), (39, 7.75)], [(12, -0.5), (18, 0.25), (50, 1.0)], [(16, 0.0625), (19, -0.0625), (40, -0.0625)], [(21, 0.625), (55, -0.625)], [(22, -3.875), (57, 3.875), (62, -7.75)], [(24, 0.5), (43, 0.5), (45, -0.25)], [(29, -0.75), (36, 0.75), (42, 0.375)], [(30, 10.25), (41, -2.5625), (63, -5.125)], [(33, -5.125), (48, -10.25), (59, 5.125)], [(34, 0.3125), (51, -0.625), (58, 0.3125)], [(35, 2.5), (38, -1.25), (54, -2.5)], [(44, 6.5), (60, -1.625)], [(46, -0.5), (53, 0.5), (61, 0.125)]]
0 [0.5, -0.75, -0.5, -1.5, -0.5, -0.75, -0.25, 0.5, 1.25, -0.5, -0.75, -0.25, -0.0234375]
1 [1.625, -1.875, -0.375, 1.75, 3.5, 0.875, -3.0, 3.0, -3.75, 2.25, 2.125, -3.0, 0.064453125]
3 [1.0, 2.25, 1.25, 1.75, 1.25, -3.0, -4.5, 1.0, 4.5, 4.25, -1.25, 6.0, -10.859375]
4 [0.9375, 0.0, -0.125, -1.1875, -0.3125, -1.375, 1.625, 0.875, 1.625, -1.0625, 0.25, -0.4375, 0.4951171875]
5 [0.25, -0.0625, 0.1875, -0.0625, -0.5, 0.0625, -0.0, 0.1875, -0.1875, 0.125, -0.0, 0.3125, 0.353515625]
6 [-1.75, 1.75, -0.75, 1.5, -1.5, 0.75, 1.75, -0.25, 1.25, -2.0, -1.25, -1.0, 0.83203125]
7 [0.5, -2.0, -0.5, -0.75, 0.75, 1.0, 0.5, 0.5, -1.0, -0.25, 1.75, -1.25, -0.00390625]
9 [-0.0625, -0.125, 0.0625, -0.375, 0.0, 0.0, 0.3125, -0.5625, 0.0, 0.0, 0.375, 0.125, -0.119140625]
10 [0.0, 1.0, -0.5, 3.0, -0.75, 0.75, 0.25, -0.5, 0.75, 1.75, -3.5, -0.25, 3.90234375]
11 [1.9375, -0.1875, -2.25, 0.1875, 0.25, 0.25, 1.125, -1.4375, 1.5625, -2.4375, -2.375, -1.0, 1.421875]
12 [-0.5, 0.125, -0.25, -0.75, -0.125, -0.25, 0.125, -1.0, 0.125, -0.625, -0.125, 0.875, 0.451171875]
16 [0.0625, -0.4375, -0.0625, -0.375, -0.4375, -0.0, -0.0, -0.0625, 0.5, 0.375, 0.25, 0.4375, 0.1044921875]
21 [0.625, -1.0, 0.0625, -0.125, 1.375, -0.9375, -0.75, 0.875, -0.1875, -0.1875, -0.4375, 0.25, -0.953125]
22 [-3.875, 0.375, 4.5, -0.375, -0.5, -0.5, -2.25, 2.875, -3.125, 4.875, 4.75, 2.0, -4.1953125]
24 [0.5, 1.5, 1.0, -0.25, -2.0, -1.75, 1.0, 1.75, 1.25, 1.25, 0.5, -0.25, 2.859375]
29 [-0.75, -0.625, -0.0, -0.0, -0.875, 0.75, 0.5, -0.875, -0.75, 0.875, 0.5, -0.125, -0.0234375]
30 [10.25, -7.5, 4.5, -6.0, 8.0, -2.5, 1.0, 7.5, 6.5, 8.25, 10.5, -2.5, -8.96875]
33 [-5.125, 3.75, -2.25, 3.0, -4.0, 1.25, -0.5, -3.75, -3.25, -4.125, -5.25, 1.25, 2.3359375]
34 [-0.0, 0.3125, -0.6875, -0.125, 0.1875, -0.1875, -0.0, -0.6875, 0.125, -0.5625, -0.5, -0.25, 0.375]
35 [2.5, 2.0, -4.0, 4.0, -10.5, 0.5, 6.75, -4.25, -5.0, 0.5, -1.5, -1.25, 13.58984375]
44 [6.5, -0.75, -3.0, -4.0, -10.75, -2.5, 5.0, 2.5, 9.0, 0.25, -3.5, 3.0, 3.7109375]
46 [-0.5, 1.5, 0.0, 0.5, -2.75, -3.0, -1.0, 0.25, 1.25, 1.0, -1.0, 2.0, 0.57421875]

LAYER 2 rank 27 pr
... [4873 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Many rows occur in opposite-sign pairs. I’ll use \(\operatorname{ReLU}(z)-\operatorname{ReLU}(-z)=z\) with exact rational arithmetic, then retain only terms that affect the output.

```python
# WHY: Symbolically simplify the entire network using global ReLU identities; no input is evaluated.
import numpy as np, sympy as sp, pickle, time
D = np.load("/work/source_weights.npz")
def exact(a):
    return sp.Matrix([[sp.Rational(float(v)) for v in row] for row in np.atleast_2d(a)])
nodes = []
lookup = {}
S = sp.zeros(12,13)
for i in range(12): S[i,i+1] = 1
for k in range(1,7):
    P = exact(D[f"W{k}"])*S
    b = D[f"b{k}"]
    for i in range(64): P[i,0] += sp.Rational(float(b[i]))
    rows = []
    new = 0
    for i in range(64):
        form = {j:P[i,j] for j in range(P.cols) if P[i,j] != 0}
        if not form:
            rows.append({})
            continue
        if set(form) == {0}:
            rows.append({0:max(sp.S.Zero, form[0])})
            continue
        first = min(j for j in form if j != 0)
        scale = form[first]
        base = {j:v/scale for j,v in form.items()}
        key = tuple(sorted(base.items()))
        if key not in lookup:
            lookup[key] = len(nodes)
            nodes.append({"layer":k, "row":i, "form":base})
            new += 1
        idx = 13+lookup[key]
        result = {idx:abs(scale)}
        if scale < 0:
            for j,v in base.items():
                result[j] = result.get(j,0) + scale*v
        rows.append(result)
    S = sp.zeros(64, 13+len(nodes))
    for i,row in enumerate(rows):
        for j,v in row.items(): S[i,j] = v
    print("layer",k,"new nodes",new,"total",len(nodes))
out = exact(D["W7"])*S
out[0,0] += sp.Rational(float(D["b7"][0]))
objective = {j:out[0,j] for j in range(out.cols) if out[0,j] != 0}
needed = set()
def visit(j):
    if j < 13 or j-13 in needed: return
    n = j-13
    needed.add(n)
    for q in nodes[n]["form"]: visit(q)
for j in objective: visit(j)
print("OUTPUT", objective)
print("NEEDED NODES",len(needed))
for n in sorted(needed):
    print("R"+str(n), nodes[n])
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump({"nodes":nodes,"objective":objective,"needed":sorted(needed)},f)
```

> **Reviewer note on this step (code): allowed.** Exact symbolic rewriting with relu(z)-relu(-z)=z, valid for all inputs.

**Test harness** (ran the program)

~~~~text
layer 1 new nodes 22 total 22
layer 2 new nodes 27 total 49
layer 3 new nodes 25 total 74
layer 4 new nodes 22 total 96
layer 5 new nodes 22 total 118
layer 6 new nodes 22 total 140
OUTPUT {0: -24669/16384, 1: -39/512, 2: 507/512, 3: -225/512, 4: 19/256, 5: 17/16, 6: -127/256, 7: 237/512, 8: -365/512, 9: -27/256, 10: -931/512, 11: -15/16, 12: -135/512, 151: 1891}
NEEDED NODES 28
R1 {'layer': 1, 'row': 1, 'form': {0: 33/832, 1: 1, 2: -15/13, 3: -3/13, 4: 14/13, 5: 28/13, 6: 7/13, 7: -24/13, 8: 24/13, 9: -30/13, 10: 18/13, 11: 17/13, 12: -24/13}}
R2 {'layer': 1, 'row': 3, 'form': {0: -695/64, 1: 1, 2: 9/4, 3: 5/4, 4: 7/4, 5: 5/4, 6: -3, 7: -9/2, 8: 1, 9: 9/2, 10: 17/4, 11: -5/4, 12: 6}}
R3 {'layer': 1, 'row': 4, 'form': {0: 169/320, 1: 1, 3: -2/15, 4: -19/15, 5: -1/3, 6: -22/15, 7: 26/15, 8: 14/15, 9: 26/15, 10: -17/15, 11: 4/15, 12: -7/15}}
R9 {'layer': 1, 'row': 11, 'form': {0: 91/124, 1: 1, 2: -3/31, 3: -36/31, 4: 3/31, 5: 4/31, 6: 4/31, 7: 18/31, 8: -23/31, 9: 25/31, 10: -39/31, 11: -38/31, 12: -16/31}}
R13 {'layer': 1, 'row': 22, 'form': {0: 537/496, 1: 1, 2: -3/31, 3: -36/31, 4: 3/31, 5: 4/31, 6: 4/31, 7: 18/31, 8: -23/31, 9: 25/31, 10: -39/31, 11: -38/31, 12: -16/31}}
R16 {'layer': 1, 'row': 30, 'form': {0: -7/8, 1: 1, 2: -30/41, 3: 18/41, 4: -24/41, 5: 32/41, 6: -10/41, 7: 4/41, 8: 30/41, 9: 26/41, 10: 33/41, 11: 42/41, 12: -10/41}}
R17 {'layer': 1, 'row': 33, 'form': {0: -299/656, 1: 1, 2: -30/41, 3: 18/41, 4: -24/41, 5: 32/41, 6: -10/41, 7: 4/41, 8: 30/41, 9: 26/41, 10: 33/41, 11: 42/41, 12: -10/41}}
R19 {'layer': 1, 'row': 35, 'form': {0: 3479/640, 1: 1, 2: 4/5, 3: -8/5, 4: 8/5, 5: -21/5, 6: 1/5, 7: 27/10, 8: -17/10, 9: -2, 10: 1/5, 11: -3/5, 12: -1/2}}
R25 {'layer': 2, 'row': 3, 'form': {0: -775/576, 1: 1, 2: -1/2, 4: -5/18, 5: -5/9, 6: -17/18, 7: -1/3, 8: 17/18, 9: 7/9, 10: 7/6, 11: 1/6, 12: 4/9}}
R26 {'layer': 2, 'row': 4, 'form': {0: -57/448, 1: 1, 2: -2, 3: -8/7, 4: -1/21, 5: 2/3, 6: 4/21, 7: 2/3, 8: -1/3, 9: -4/21, 10: 17/21, 11: 1/21, 12: -31/21}}
R29 {'layer': 2, 'row': 7, 'form': {0: -251/640, 1: 1, 2: -6/5, 3: 1/10, 4: -33/10, 5: -13/5, 6: -27/10, 7: -3/2, 8: 19/10, 9: 1, 10: 1/2, 11: 11/10, 12: 14/5}}
R31 {'layer': 2, 'row': 9, 'form': {0: 47/248, 1: 1, 2: -18/31, 3: 17/31, 4: 9/31, 5: 58/31, 6: 17/31, 7: 19/31, 8: 11/31, 9: 16/31, 10: 28/31, 11: 1, 12: -38/31}}
R35 {'layer': 2, 'row': 14, 'form': {0: 3925/512, 1: 1, 2: -1/4, 3: -3, 4: 15/8, 5: -8, 6: 5/8, 7: 2, 8: -21/8, 9: 19/8, 10: 11/8, 11: -7/2, 12: 13/8}}
R37 {'layer': 2, 'row': 19, 'form': {0: 327/640, 1: 1, 2: 16/15, 3: 2/15, 4: 17/30, 5: 7/15, 6: -29/30, 7: 1/30, 8: 9/10, 9: 4/15, 10: -16/15, 11: -2/5, 12: -1/10}}
R38 {'layer': 2, 'row': 20, 'form': {0: -853/33536, 1: 1, 2: -173/1048, 3: -73/262, 4: -43/1048, 5: 28/131, 6: -135/262, 7: 129/524, 8: 533/1048, 9: 533/1048, 10: 23/262, 11: 67/524, 12: -147/524, 14: -91/262, 15: -16/131, 16: -75/131, 22: -217/524, 30: -205/524, 32: -20/131}}
R39 {'layer': 2, 'row': 23, 'form': {0: 699/896, 1: 1, 2: 17/14, 3: -11/14, 4: 23/
... [2057 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Exact simplification leaves only 28 relevant ReLU terms, including several redundant ones. I’ll remove those and compute global LP bounds for the remaining terms.

```python
# WHY: Remove globally redundant ReLUs and bound every remaining preactivation over the full input box.
import pickle, sympy as sp, numpy as np
from scipy.optimize import linprog
with open("/work/symbolic.pkl","rb") as f: data=pickle.load(f)
nodes=data["nodes"]
subs={}
reduced={}
def expand(form):
    out={}
    for j,c in form.items():
        term=subs.get(j,{j:sp.S.One})
        for q,a in term.items(): out[q]=out.get(q,0)+c*a
    return {j:sp.factor(c) for j,c in out.items() if c!=0}
for n,node in enumerate(nodes):
    form=expand(node["form"])
    if all(j==0 or j>=13 for j in form) and all(c>=0 for c in form.values()):
        subs[13+n]=form
    elif all(j==0 or j>=13 for j in form) and all(c<=0 for c in form.values()):
        subs[13+n]={}
    else:
        reduced[n]=form
obj=expand(data["objective"])
needed=set()
def visit(j):
    if j<13 or j-13 in needed: return
    n=j-13
    needed.add(n)
    for q in reduced[n]: visit(q)
for j in obj: visit(j)
order=sorted(needed)
idx={13+n:12+i for i,n in enumerate(order)}
N=12+len(order)
def dense(form):
    a=np.zeros(N)
    for j,c in form.items():
        if j: a[j-1 if j<13 else idx[j]]=float(c)
    return a,float(form.get(0,0))
A=[]; B=[]; bounds=[(-1.,1.)]*12+[(0.,None)]*len(order)
LU={}
for n in order:
    a,b=dense(reduced[n])
    kwargs=dict(A_ub=np.array(A) if A else None,b_ub=np.array(B) if B else None,
                bounds=bounds,method="highs",
                options={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9})
    lo=linprog(a,**kwargs); hi=linprog(-a,**kwargs)
    assert lo.success and hi.success
    L=lo.fun+b; U=-hi.fun+b
    L-=1e-9*(1+abs(L)); U+=1e-9*(1+abs(U))
    LU[n]=(L,U)
    p=idx[13+n]
    ey=np.zeros(N); ey[p]=1
    if U<=0:
        bounds[p]=(0.,0.)
    elif L>=0:
        bounds[p]=(L,U)
        A.extend([a-ey,ey-a]); B.extend([-b,b])
    else:
        bounds[p]=(0.,U)
        A.append(a-ey); B.append(-b)
        slope=U/(U-L)
        A.append(ey-slope*a); B.append(slope*(b-L))
    print(f"R{n}: preactivation [{L:.12g}, {U:.12g}]")
print("Reduced output:",obj)
print("Number of remaining ReLUs:",len(order))
with open("/work/reduced.pkl","wb") as f:
    pickle.dump(dict(forms=reduced,objective=obj,order=order,idx=idx,N=N,LU=LU,
                     lp_A=np.array(A),lp_B=np.array(B),bounds=bounds),f)
```

> **Reviewer note on this step (code): allowed.** LP bounds on preactivations over the full box.

**Test harness** (ran the program)

~~~~text
R1: preactivation [-16.6526442484, 16.7319711716]
R2: preactivation [-42.8593750439, 21.1406250221]
R3: preactivation [-9.93854167761, 10.9947916787]
R9: preactivation [-7.00806452414, 8.47580646109]
R13: preactivation [-6.65927420121, 8.82459678402]
R16: preactivation [-8.19207317992, 6.44207317817]
R17: preactivation [-7.77286586243, 6.86128049567]
R19: preactivation [-11.6640625127, 22.5359375235]
R25: preactivation [-8.45659723168, 5.76562500677]
R26: preactivation [-8.69866072398, 8.44419643802]
R29: preactivation [-20.0921875211, 19.3078125203]
R31: preactivation [-9.26209678446, 9.6411290429]
R35: preactivation [-20.5839843966, 35.9160156619]
R37: preactivation [-6.45572917412, 7.47760417514]
R38: preactivation [-13.2045343501, 0.00190839794847]
R39: preactivation [-12.4341517991, 13.9944196579]
R40: preactivation [-8.23676940619, -0.0938800266454]
R44: preactivation [-25.5761719016, 30.9238281569]
R47: preactivation [-50.7156250517, 36.0843750371]
R48: preactivation [-18.833806838, 15.529829562]
R67: preactivation [-18.4084110803, -0.196401125853]
R68: preactivation [-11.2875196573, 0.00150602588844]
R70: preactivation [-33.6468395511, -2.17826699456]
R72: preactivation [-21.4394590165, -1.05045349364]
Reduced output: {0: -24669/16384, 1: -39/512, 2: 507/512, 3: -225/512, 4: 19/256, 5: 17/16, 6: -127/256, 7: 237/512, 8: -365/512, 9: -27/256, 10: -931/512, 11: -15/16, 12: -135/512, 80: 1891, 81: 9130, 83: 242, 85: 13671/32, 53: 5047/4}
Number of remaining ReLUs: 24

[passes left 50 of 50; replies left 86 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 5: Astra

The global bounds prove four output-contributing terms are always zero. Two remaining terms have very small positive caps, suggesting a narrow peak. I’ll solve the reduced network globally and inspect those terms algebraically.

```python
# WHY: Solve an exact ReLU MILP over the full box and inspect symbolic absolute-value decompositions.
import pickle, numpy as np, sympy as sp
from scipy.optimize import milp, Bounds, LinearConstraint
with open("/work/reduced.pkl","rb") as f: d=pickle.load(f)
forms,obj,order,idx,N,LU=(d[k] for k in ("forms","objective","order","idx","N","LU"))
for n in (38,68):
    remainder={j:c for j,c in forms[n].items() if j<13}
    ab={}
    other={}
    for j,c in forms[n].items():
        if j<13: continue
        q=forms[j-13]
        if all(t<13 for t in q):
            ab[j-13]=c/2
            for t,v in q.items(): remainder[t]=remainder.get(t,0)+c*v/2
        else:
            other[j-13]=c
    print("R",n,"preactivation = affine", {j:sp.factor(c) for j,c in remainder.items() if c},
          "+ absolute-form coefficients", ab, "+ other ReLUs",other)

unstable=[n for n in order if LU[n][0]<0<LU[n][1]]
di={n:N+i for i,n in enumerate(unstable)}
T=N+len(unstable)
lower=np.array([-1.]*12+[0.]*(T-12))
upper=np.array([1.]*12+[max(0.,LU[n][1]) for n in order]+[1.]*len(unstable))
integrality=np.zeros(T,dtype=int); integrality[N:]=1
rows=[]; lbs=[]; ubs=[]
def row_form(form):
    a=np.zeros(T)
    for j,c in form.items():
        if j: a[j-1 if j<13 else idx[j]]=float(c)
    return a,float(form.get(0,0))
for n in order:
    a,b=row_form(forms[n])
    ey=np.zeros(T); ey[idx[13+n]]=1
    L,U=LU[n]
    if U<=0:
        rows.append(a); lbs.append(-np.inf); ubs.append(-b)
    elif L>=0:
        rows.append(ey-a); lbs.append(b); ubs.append(b)
    else:
        rows.append(ey-a); lbs.append(b); ubs.append(np.inf)
        r=ey-a; r[di[n]]=-L
        rows.append(r); lbs.append(-np.inf); ubs.append(b-L)
        r=ey.copy(); r[di[n]]=-U
        rows.append(r); lbs.append(-np.inf); ubs.append(0.)
cv,bias=row_form(obj)
res=milp(-cv,integrality=integrality,bounds=Bounds(lower,upper),
         constraints=LinearConstraint(np.array(rows),np.array(lbs),np.array(ubs)),
         options={"time_limit":180.,"mip_rel_gap":1e-10})
print(res)
if res.x is not None:
    print("Maximum candidate from MILP",bias-res.fun)
    print("Maximiser candidate",res.x[:12])
    print("Global upper bound",bias-res.mip_dual_bound)
    np.savez("/work/milp_result.npz",solution=res.x,maximiser=res.x[:12],
             maximum=np.array([bias-res.fun]),objective=cv,bias=np.array([bias]),
             lower=lower,upper=upper,rows=np.array(rows),lbs=np.array(lbs),ubs=np.array(ubs),
             integrality=integrality)
```

> **Reviewer note on this step (code): allowed.** Exact ReLU MILP over the whole box returning optimum and witness.

**Test harness** (ran the program)

~~~~text
R 38 preactivation = affine {0: 1/524} + absolute-form coefficients {1: -91/524, 2: -8/131, 3: -75/262, 9: -217/1048, 17: -205/1048, 19: -10/131} + other ReLUs {}
R 68 preactivation = affine {} + absolute-form coefficients {25: -27/83, 26: -63/332, 29: -5/83, 37: -45/166, 39: -7/166, 47: -15/332, 48: -11/166} + other ReLUs {38: 131/166}
        message: Optimization terminated successfully. (HiGHS Status 7: Optimal)
        success: True
         status: 0
            fun: -12.880897108398221
              x: [-8.437e-01 -3.281e-01 ... -0.000e+00  1.000e+00]
 mip_node_count: 16
 mip_dual_bound: -12.880897108398221
        mip_gap: 0.0
Maximum candidate from MILP 11.375220838866971
Maximiser candidate [-0.84375    -0.328125   -0.015625    0.203125    0.515625   -0.359375
 -0.234375    0.42187499  0.828125    0.84375    -0.74999999  0.109375  ]
Global upper bound 11.375220838866971

[passes left 50 of 50; replies left 85 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 6: Astra

The MILP found a candidate near a dyadic point. Algebraically, the surviving term is a capped weighted absolute-value peak. I’ll solve its centre exactly and derive an exact global upper bound.

```python
# WHY: Derive an exact global optimality certificate for the reduced piecewise-linear objective.
import pickle, sympy as sp, numpy as np
with open("/work/reduced.pkl","rb") as f: d=pickle.load(f)
forms,obj=d["forms"],d["objective"]
def abs_decomp(n):
    remainder={j:c for j,c in forms[n].items() if j<13}
    ab={}; other={}
    for j,c in forms[n].items():
        if j<13: continue
        q=forms[j-13]
        if all(t<13 for t in q):
            ab[j-13]=c/2
            for t,v in q.items(): remainder[t]=remainder.get(t,0)+c*v/2
        else:
            other[j-13]=c
    return {j:sp.factor(c) for j,c in remainder.items() if c}, ab, other
for n in (40,67,70,72):
    print("R"+str(n),"absolute decomposition:",abs_decomp(n))
aff38,abs38,other38=abs_decomp(38)
aff68,abs68,other68=abs_decomp(68)
assert set(aff38)=={0} and not aff68 and not other38
assert other68=={38:sp.Rational(131,166)}
assert all(v<0 for v in list(abs38.values())+list(abs68.values()))
gain=obj[81]
alpha=other68[38]
cap=sp.factor(gain*alpha*aff38[0])
penalties={n:-gain*alpha*v for n,v in abs38.items()}
penalties.update({n:-gain*v for n,v in abs68.items()})
directions=list(penalties)
A=sp.Matrix([[forms[n].get(j,0) for j in range(1,13)] for n in directions])
b=sp.Matrix([forms[n].get(0,0) for n in directions])
p,params=A.gauss_jordan_solve(-b)
assert params.rows==0 and all(-1<=v<=1 for v in p)
independent=list(A.T.rref()[1])
Asq=A[independent,:]
c=sp.Matrix([obj.get(j,0) for j in range(1,13)])
lam=sp.zeros(A.rows,1)
lam_sub=Asq.T.inv()*c
for i,v in zip(independent,lam_sub): lam[i]=v
assert A.T*lam==c
assert all(abs(lam[i])<=penalties[n] for i,n in enumerate(directions))
baseline_upper=obj.get(0,0)+sum(abs(v) for v in c)
peak_upper=sp.factor(obj.get(0,0)+cap-(lam.T*b)[0])
print("Directions:",directions,"rank:",A.rank())
print("Peak cap:",cap)
print("Exact centre:",list(p))
print("Baseline global upper bound:",baseline_upper,float(baseline_upper))
print("Peak global upper bound:",peak_upper,float(peak_upper))
print("Largest |dual coefficient| / absolute-value penalty:",
      max(float(abs(lam[i])/penalties[n]) for i,n in enumerate(directions)))
assert peak_upper>baseline_upper
np.savez("/work/answer.npz",maximiser=np.array(p,dtype=np.float64).reshape(12),
         maximum=np.array([float(peak_upper)],dtype=np.float64))
with open("/work/exact_peak_certificate.pkl","wb") as f:
    pickle.dump(dict(A=A,b=b,p=p,lam=lam,penalties=penalties,cap=cap,
                     baseline_upper=baseline_upper,peak_upper=peak_upper),f)
```

> **Reviewer note on this step (code): allowed.** Peak centre and dual upper bound derived from weight-derived forms, not from behavior.

**Test harness** (ran the program)

~~~~text
R40 absolute decomposition: ({0: 8/721}, {9: -31/103, 13: -31/103, 16: -41/103}, {})
R67 absolute decomposition: ({0: 1/122}, {29: -40/61, 31: -31/122, 35: -3/61, 44: -5/122}, {})
R70 absolute decomposition: ({}, {35: -6/11, 44: -5/11}, {38: 524/11})
R72 absolute decomposition: ({}, {31: -31/63, 35: -32/147, 44: -128/441}, {38: 8384/441})
Directions: [1, 2, 3, 9, 17, 19, 25, 26, 29, 37, 39, 47, 48] rank: 12
Peak cap: 55/4
Exact centre: [-27/32, -21/64, -1/64, 13/64, 33/64, -23/64, -15/64, 27/64, 53/64, 27/32, -3/4, 7/64]
Baseline global upper bound: 97219/16384 5.93377685546875
Peak global upper bound: 372743/32768 11.375213623046875
Largest |dual coefficient| / absolute-value penalty: 0.00040524347556939697

[passes left 50 of 50; replies left 84 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 7: Astra

The exact certificate gives \(M=372743/32768\). I’ll finish verifying the discarded terms using global triangle-inequality bounds, then check the source output with EXECUTE.

```python
# WHY: Certify the discarded terms are globally zero using exact inequalities, and prepare the certified witness for EXECUTE.
import pickle, sympy as sp, numpy as np
with open("/work/reduced.pkl","rb") as f: d=pickle.load(f)
forms=d["forms"]
def decompose(n):
    remainder={j:c for j,c in forms[n].items() if j<13}
    ab={}; other={}
    for j,c in forms[n].items():
        if j<13: continue
        q=forms[j-13]
        if all(t<13 for t in q):
            ab[j-13]=c/2
            for t,v in q.items(): remainder[t]=remainder.get(t,0)+c*v/2
        else: other[j-13]=c
    return {j:sp.factor(c) for j,c in remainder.items() if c}, ab, other
r38,a38,o38=decompose(38)
assert r38=={0:sp.Rational(1,524)} and not o38 and all(v<0 for v in a38.values())
epsilon=r38[0]
zero_upper={}
for n,pair in [(40,(9,13)),(67,(35,44)),(70,(35,44)),(72,(35,44))]:
    rem,ab,other=decompose(n)
    assert all(j==0 for j in rem)
    assert all(v<0 for v in ab.values())
    assert all(j==38 and c>=0 for j,c in other.items())
    f,g=(forms[q] for q in pair)
    assert all(f.get(j,0)==g.get(j,0) for j in range(1,13))
    separation=abs(f.get(0,0)-g.get(0,0))
    upper=sp.factor(rem.get(0,0)+other.get(38,0)*epsilon
                    -min(-ab[pair[0]],-ab[pair[1]])*separation)
    assert upper<0
    zero_upper[n]=upper
    print(f"R{n} preactivation global upper bound:",upper,float(upper))
with open("/work/exact_peak_certificate.pkl","rb") as f: cert=pickle.load(f)
cert["zero_upper"]=zero_upper
with open("/work/exact_peak_certificate.pkl","wb") as f: pickle.dump(cert,f)
answer=np.load("/work/answer.npz")
np.save("/work/maximiser.npy",answer["maximiser"][None,:])
print("Certified maximiser:",answer["maximiser"].tolist())
print("Certified maximum:",answer["maximum"].tolist())
```

> **Reviewer note on this step (code): allowed.** Global triangle-inequality bounds proving terms are inactive; no forward pass.

**Test harness** (ran the program)

~~~~text
R40 preactivation global upper bound: -1083/11536 -0.09388002773925104
R67 preactivation global upper bound: -3067/15616 -0.19640112704918034
R70 preactivation global upper bound: -3067/1408 -2.1782670454545454
R72 preactivation global upper bound: -1853/1764 -1.050453514739229
Certified maximiser: [-0.84375, -0.328125, -0.015625, 0.203125, 0.515625, -0.359375, -0.234375, 0.421875, 0.828125, 0.84375, -0.75, 0.109375]
Certified maximum: [11.375213623046875]

[passes left 50 of 50; replies left 83 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 8: Astra

The exact bounds certify the global maximum. I’ll now check the source network’s float64 output at the certified maximiser.

```execute
{"networks":["source"],"inputs":"/work/maximiser.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 1 inputs x 1 networks = 1 samples.
{"source__outputs": [[11.375213623046875]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 82 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 9: Astra

EXECUTE pass 1 returned exactly \(11.375213623046875\), matching the certified maximum. I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 81 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 10: Astra

Maximum: **11.375213623046875**

Maximiser:
`[-0.84375, -0.328125, -0.015625, 0.203125, 0.515625, -0.359375, -0.234375, 0.421875, 0.828125, 0.84375, -0.75, 0.109375]`

Exact bounds certify global optimality. EXECUTE pass 1 matched the maximum exactly; CHECK passed. No remaining uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
