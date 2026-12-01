# Conversation: Find a network's largest output (spike finished in layer 4), case 02

| | |
|---|---|
| Task | [Find a network's largest output](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 11 |
| Test runs used | 1 of 50 |
| Thinking time | 12 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver propagated every unit backwards to the input as an exact rational expression, using the ReLU identities for opposite/proportional rows. Units whose whole-box interval was fixed were folded into affine terms, which left 37 ReLU nodes feeding the output. It then ran an LP-relaxed MILP over the reduced network, re-solved the MILP's activation region as an exact LP to get a dyadic vertex and value 62635/4096, and certified global optimality by rational LP duality bounds on 'special' nodes plus a 2^9 branch enumeration with infeasibility certificates.

**Rule check (followed the rules):** The solver found the maximum by exact symbolic reduction, a global MILP, a region LP and branch-level LP certificates over the full box, then checked the point with one EXECUTE pass. No forward pass outside EXECUTE and no fitting was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for structure, then use exact or bounding optimization over the box rather than evaluating chosen inputs outside EXECUTE.

```python
# WHY: Inspect supplied weight tensors and their structural sparsity without evaluating the network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in range(1, 8):
    A, b = W[f"W{k}"], W[f"b{k}"]
    print(f"layer {k}: shape={A.shape}, nonzero={np.count_nonzero(A)}, "
          f"weight_range=({A.min()}, {A.max()}), bias_range=({b.min()}, {b.max()})")
    print(" row nnz:", np.count_nonzero(A, axis=1).tolist())
    vals, counts = np.unique(A, return_counts=True)
    if len(vals) <= 35:
        print(" weight values:", list(zip(vals.tolist(), counts.tolist())))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{key: np.array(value) for key, value in W.items()})
```


I’ll use this inspection to select an exact optimization formulation.

> **Reviewer note on this step (code): allowed.** This block only reports shapes, sparsity and value ranges of the weights.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4', 'W5', 'b5', 'W6', 'b6', 'W7', 'b7']
layer 1: shape=(64, 12), nonzero=747, weight_range=(-11.75, 11.75), bias_range=(-65.953125, 65.953125)
 row nnz: [12, 12, 12, 11, 12, 11, 12, 11, 12, 11, 12, 12, 12, 12, 12, 12, 12, 12, 11, 12, 11, 12, 12, 12, 12, 12, 12, 12, 11, 12, 11, 11, 11, 11, 11, 12, 11, 11, 12, 12, 12, 12, 12, 11, 11, 12, 12, 11, 12, 12, 12, 11, 12, 12, 11, 11, 12, 11, 12, 12, 12, 12, 12, 12]
layer 2: shape=(64, 64), nonzero=2632, weight_range=(-480.0, 60.0), bias_range=(-174.2578125, 224.46484375)
 row nnz: [37, 57, 46, 13, 40, 47, 50, 48, 47, 55, 48, 57, 20, 40, 11, 25, 42, 48, 41, 47, 38, 33, 33, 43, 48, 55, 50, 51, 40, 46, 43, 46, 46, 20, 10, 47, 57, 42, 37, 47, 42, 47, 46, 55, 43, 42, 42, 42, 33, 41, 41, 46, 42, 51, 38, 37, 42, 18, 38, 17, 41, 48, 41, 48]
layer 3: shape=(64, 64), nonzero=2409, weight_range=(-512.0, 179.0), bias_range=(-38.5859375, 38.5859375)
 row nnz: [19, 48, 44, 41, 28, 41, 36, 5, 47, 38, 47, 40, 36, 47, 40, 40, 26, 28, 45, 34, 36, 48, 49, 29, 38, 17, 50, 17, 36, 44, 48, 44, 45, 14, 38, 41, 45, 41, 7, 34, 44, 29, 38, 42, 38, 42, 34, 49, 44, 48, 29, 35, 26, 49, 35, 45, 45, 34, 47, 50, 38, 41, 35, 41]
layer 4: shape=(64, 64), nonzero=2228, weight_range=(-160.0, 60.0), bias_range=(-176.765625, 176.765625)
 row nnz: [43, 37, 37, 39, 28, 35, 14, 37, 48, 37, 43, 36, 37, 10, 37, 47, 37, 41, 43, 25, 8, 25, 37, 32, 47, 37, 32, 48, 37, 43, 25, 2, 28, 44, 50, 11, 4, 37, 43, 34, 35, 34, 28, 44, 43, 48, 38, 12, 36, 47, 13, 41, 50, 38, 44, 35, 36, 39, 32, 41, 38, 50, 37, 34]
layer 5: shape=(64, 64), nonzero=2463, weight_range=(-56.0, 28.0), bias_range=(-26.40625, 26.40625)
 row nnz: [34, 37, 40, 5, 35, 6, 30, 41, 42, 42, 39, 34, 38, 34, 40, 40, 39, 36, 41, 45, 34, 51, 52, 45, 34, 52, 45, 36, 42, 41, 47, 30, 47, 33, 33, 40, 30, 37, 35, 42, 35, 33, 40, 34, 38, 47, 39, 33, 41, 33, 33, 42, 42, 40, 36, 51, 41, 40, 37, 52, 40, 41, 40, 51]
layer 6: shape=(64, 64), nonzero=2729, weight_range=(-48.0, 48.0), bias_range=(-41.0625, 41.0625)
 row nnz: [48, 32, 32, 41, 1, 45, 48, 45, 47, 45, 45, 48, 44, 38, 48, 49, 48, 43, 46, 43, 48, 46, 41, 44, 43, 41, 46, 32, 48, 43, 44, 49, 47, 44, 43, 38, 49, 46, 41, 2, 49, 46, 43, 38, 44, 37, 46, 46, 48, 44, 49, 45, 46, 49, 47, 43, 37, 48, 37, 41, 45, 46, 41, 43]
layer 7: shape=(1, 64), nonzero=64, weight_range=(-0.25, 2.0), bias_range=(-1.625, -1.625)
 row nnz: [64]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The dense layers may contain paired units that simplify by \(\mathrm{ReLU}(t)-\mathrm{ReLU}(-t)=t\). I’ll check these identities before building the optimizer.

```python
# WHY: Identify proportional and opposite affine rows, which permit exact algebraic simplification.
import numpy as np
D = np.load("/work/source_weights.npz")
for k in range(1, 7):
    A = np.column_stack((D[f"W{k}"], D[f"b{k}"]))
    groups = {}
    for i, row in enumerate(A):
        nz = np.flatnonzero(row)
        if len(nz):
            s = row[nz[0]]
            key = tuple(np.round(row / s, 12))
        else:
            s, key = 0., tuple(row)
        groups.setdefault(key, []).append((i, float(s)))
    print(f"\nLayer {k}: rank={np.linalg.matrix_rank(A)}, {len(groups)} affine directions")
    print("Proportional groups:", [g for g in groups.values() if len(g) > 1])
    print("Single rows:", [g[0][0] for g in groups.values() if len(g) == 1])
print("\nOutput weights:", D["W7"].tolist(), "bias:", D["b7"].tolist())
```

> **Reviewer note on this step (code): allowed.** It groups proportional affine rows using the weights alone.

**Test harness** (ran the program)

~~~~text

Layer 1: rank=13, 22 affine directions
Proportional groups: [[(0, -1.1875), (27, 2.375), (59, -4.75)], [(1, -1.0625), (42, 1.0625), (53, 1.0625)], [(2, -2.0), (25, 0.5)], [(3, -10.5), (36, 10.5), (57, 2.625)], [(4, -2.25), (21, -0.5625), (39, 0.5625)], [(5, 0.5), (7, -0.25), (33, -0.125)], [(6, -1.125), (41, 1.125), (52, 2.25)], [(8, -3.625), (15, 1.8125), (62, 3.625)], [(9, -0.625), (20, -0.3125), (43, 0.3125)], [(10, -0.125), (26, -0.125), (48, 0.5)], [(11, -3.75), (35, 3.75), (45, 0.9375)], [(12, -0.3125), (40, 0.625), (63, 0.3125)], [(13, -4.75), (56, 4.75)], [(14, -0.5), (23, 0.25), (49, -1.0)], [(16, -0.75), (29, 3.0), (38, -1.5)], [(17, 0.0625), (19, -0.0625), (58, 0.0625)], [(18, 1.25), (30, 0.3125), (44, -0.625)], [(22, 3.0), (24, -3.0), (61, 6.0)], [(28, -0.375), (32, -0.1875), (47, 0.1875)], [(31, 1.125), (37, -0.5625), (51, -1.125)], [(34, 0.0625), (54, 0.125), (55, -0.125)], [(46, 4.25), (50, -4.25), (60, 4.25)]]
Single rows: []

Layer 2: rank=28, 28 affine directions
Proportional groups: [[(0, -0.5), (38, 0.5), (55, -2.0)], [(1, 8.0), (11, -4.0), (36, 4.0)], [(2, 16.0), (31, -4.0), (32, 8.0)], [(4, 8.0), (13, -2.0), (28, -2.0)], [(5, 4.0), (35, -4.0), (39, -2.0)], [(6, 1.0), (26, -1.0)], [(7, -8.0), (10, 2.0), (17, -8.0)], [(8, 2.0), (19, 8.0), (41, -4.0)], [(9, -8.0), (25, -8.0), (43, 2.0)], [(16, 2.0), (47, -2.0)], [(18, 2.0), (50, -4.0), (62, 2.0)], [(20, 1.0), (54, -0.25), (58, 1.0)], [(21, 1.0), (22, 0.5), (48, -0.5)], [(23, 4.0), (30, -4.0), (44, -1.0)], [(24, 12.0), (61, 12.0), (63, -12.0)], [(27, -4.0), (53, 2.0)], [(29, -4.0), (42, 1.0), (51, -4.0)], [(37, 8.0), (40, -8.0), (56, -4.0)], [(45, 4.0), (46, 2.0), (52, -4.0)], [(49, -1.0), (60, 1.0)]]
Single rows: [3, 12, 14, 15, 33, 34, 57, 59]

Layer 3: rank=32, 32 affine directions
Proportional groups: [[(1, 3.0), (49, -1.5)], [(2, -2.0), (29, 8.0)], [(3, -3.0), (61, 3.0)], [(4, -2.0), (17, 2.0)], [(5, -2.5), (63, 5.0)], [(6, -7.5), (12, 7.5)], [(8, -4.0), (58, 4.0)], [(9, 1.0), (44, -4.0)], [(10, -2.0), (13, 2.0)], [(11, -0.5), (14, 0.5), (15, -1.0)], [(16, 0.75), (52, -0.75)], [(18, 0.5), (56, -1.0)], [(19, -12.0), (57, 3.0)], [(20, 2.5), (28, -5.0)], [(21, -4.0), (30, 4.0)], [(22, -0.5), (47, -0.5), (53, 1.0)], [(23, 1.0), (41, 1.0), (50, -0.5)], [(24, 2.0), (60, -4.0)], [(26, 6.0), (59, -3.0)], [(31, -0.5), (40, 1.0), (48, 0.25)], [(32, 2.0), (36, -4.0), (55, -4.0)], [(34, 2.0), (42, -8.0)], [(35, -5.0), (37, 5.0)], [(39, 3.0), (46, -3.0)], [(43, -2.0), (45, 2.0)], [(51, -3.0), (54, 0.75), (62, 3.0)]]
Single rows: [0, 7, 25, 27, 33, 38]

Layer 4: rank=27, 27 affine directions
Proportional groups: [[(0, 2.0), (18, 0.5), (29, -0.5)], [(1, 6.0), (22, 12.0), (37, -3.0)], [(2, -2.0), (25, -2.0), (62, 8.0)], [(3, -3.0), (57, 3.0)], [(4, 2.0), (32, -1.0), (42, -1.0)], [(5, -1.0), (40, 2.0), (55, -0.5)], [(7, 2.0), (14, -1.0), (28, 2.0)], [(8, -10.0), (27, 2.5), (45, -2.5)], [(9, 1.0), (12, -1.0), (16, -1.0)], [(10, -0.5), (38, 2.0), (44, 1.0)], [(11, -1.0), (48, -2.0), (56, 2.0
... [2830 more characters in messages.jsonl]
~~~~

### Step 3: Astra

There are many exact opposite-row pairs. I’ll simplify them symbolically and retain only the nonlinear terms that affect the output.

```python
# WHY: Build an exact rational symbolic representation using ReLU identities and whole-box bounds; no inputs are evaluated.
from fractions import Fraction as F
import numpy as np
import pickle

D = np.load("/work/source_weights.npz")
nodes, lookup, bounds = [], {}, {i: (F(-1), F(1)) for i in range(12)}

def add_scaled(out, expr, scale):
    if not scale:
        return
    for j, v in expr.items():
        out[j] = out.get(j, F(0)) + scale * v
        if not out[j]:
            del out[j]

def interval(expr):
    lo = hi = expr.get(-1, F(0))
    for j, v in expr.items():
        if j == -1:
            continue
        a, b = bounds[j]
        lo += v * (a if v > 0 else b)
        hi += v * (b if v > 0 else a)
    return lo, hi

def relu_symbolic(expr, location):
    lo, hi = interval(expr)
    if lo >= 0:
        return expr.copy()
    if hi <= 0:
        return {}
    pivot = min(j for j in expr if j != -1)
    scale = expr[pivot]
    normal = {j: v / scale for j, v in expr.items()}
    key = tuple(sorted(normal.items()))
    if key not in lookup:
        idx = 12 + len(nodes)
        a, b = interval(normal)
        bounds[idx] = (max(F(0), a), max(F(0), b))
        nodes.append({"id": idx, "expr": normal, "location": location, "prebounds": (a, b)})
        lookup[key] = idx
    idx = lookup[key]
    out = {idx: abs(scale)}
    if scale < 0:
        add_scaled(out, normal, scale)
    return out

hidden = [{i: F(1)} for i in range(12)]
layers = []
for k in range(1, 7):
    new_hidden = []
    for i, (row, bias) in enumerate(zip(D[f"W{k}"], D[f"b{k}"])):
        expr = {-1: F(float(bias))} if bias else {}
        for j in np.flatnonzero(row):
            add_scaled(expr, hidden[j], F(float(row[j])))
        new_hidden.append(relu_symbolic(expr, (k, i)))
    hidden = new_hidden
    layers.append(hidden)
    print("After layer", k, "symbolic ReLU nodes:", len(nodes))

output = {-1: F(float(D["b7"][0]))}
for j, c in enumerate(D["W7"][0]):
    add_scaled(output, hidden[j], F(float(c)))
needed = set(j for j in output if j >= 12)
for node in reversed(nodes):
    if node["id"] in needed:
        needed.update(j for j in node["expr"] if j >= 12)
retained = [n for n in nodes if n["id"] in needed]

def show(expr):
    return " + ".join(f"({v})*{'1' if j == -1 else ('x'+str(j) if j < 12 else 'r'+str(j))}"
                      for j, v in sorted(expr.items()))

print("\nOutput:", show(output))
print("Retained", len(retained), "of", len(nodes), "nodes")
for n in retained:
    print(f"r{n['id']} = relu({show(n['expr'])}) ; origin={n['location']}")
with open("/work/reduced.pkl", "wb") as f:
    pickle.dump({"nodes": retained, "output": output, "bounds": bounds}, f)
```

> **Reviewer note on this step (code): allowed.** It simplifies the network exactly, using interval bounds over the whole box and no concrete input.

**Test harness** (ran the program)

~~~~text
After layer 1 symbolic ReLU nodes: 20
After layer 2 symbolic ReLU nodes: 47
After layer 3 symbolic ReLU nodes: 77
After layer 4 symbolic ReLU nodes: 101
After layer 5 symbolic ReLU nodes: 122
After layer 6 symbolic ReLU nodes: 143

Output: (-58591/32768)*1 + (-287/512)*x0 + (141/256)*x1 + (-297/512)*x2 + (-57/512)*x3 + (37/512)*x4 + (-375/512)*x5 + (-5/8)*x6 + (-191/256)*x7 + (415/512)*x8 + (161/512)*x9 + (469/512)*x10 + (303/512)*x11 + (177031/64)*r35 + (520903/64)*r43 + (9061/32)*r52 + (10725/2)*r53 + (3843/2)*r57 + (1035/2)*r58 + (9296)*r59 + (75/2)*r66 + (22568)*r78 + (261)*r83 + (9468)*r95 + (102375/8)*r104 + (6363/2)*r108 + (2717/16)*r111 + (2937/2)*r112
Retained 37 of 143 nodes
r13 = relu((937/1088)*1 + (1)*x0 + (9/17)*x1 + (16/17)*x2 + (-23/17)*x3 + (-6/17)*x4 + (11/17)*x5 + (2/17)*x6 + (25/17)*x7 + (-19/17)*x8 + (-28/17)*x9 + (16/17)*x10 + (-8/17)*x11) ; origin=(1, 1)
r15 = relu((-593/1344)*1 + (1)*x0 + (5/21)*x1 + (47/42)*x2 + (-5/42)*x3 + (23/42)*x4 + (5/7)*x5 + (1/14)*x6 + (-1/2)*x7 + (11/42)*x8 + (-11/21)*x9 + (4/21)*x11) ; origin=(1, 3)
r18 = relu((-157/384)*1 + (1)*x0 + (3/2)*x1 + (2/3)*x2 + (-17/9)*x3 + (-1/18)*x4 + (1/3)*x5 + (-11/18)*x6 + (-19/9)*x7 + (4/3)*x8 + (23/18)*x9 + (-1/18)*x10 + (3/2)*x11) ; origin=(1, 6)
r27 = relu((-49/384)*1 + (1)*x0 + (-1/3)*x1 + (5/3)*x2 + (-13/24)*x3 + (-1/24)*x4 + (-1/4)*x5 + (1/8)*x6 + (-23/12)*x7 + (25/24)*x8 + (-1/6)*x9 + (-17/24)*x10 + (4/3)*x11) ; origin=(1, 22)
r28 = relu((-23/16)*1 + (1)*x0 + (2)*x1 + (2)*x2 + (-9)*x3 + (-5/3)*x4 + (4)*x5 + (-2)*x7 + (17/3)*x8 + (-4)*x9 + (19/3)*x10 + (5)*x11) ; origin=(1, 28)
r31 = relu((-605/1088)*1 + (1)*x0 + (9/17)*x1 + (16/17)*x2 + (-23/17)*x3 + (-6/17)*x4 + (11/17)*x5 + (2/17)*x6 + (25/17)*x7 + (-19/17)*x8 + (-28/17)*x9 + (16/17)*x10 + (-8/17)*x11) ; origin=(1, 46)
r32 = relu((-857/512)*1 + (1)*x0 + (-1/8)*x1 + (-7/24)*x2 + (-35/24)*x3 + (-1/24)*x4 + (11/24)*x5 + (-1/3)*x6 + (-1/8)*x7 + (-1/24)*x8 + (1/4)*x9 + (-25/24)*x10 + (1)*x11) ; origin=(2, 0)
r34 = relu((-713/832)*1 + (1)*x0 + (-1/26)*x1 + (21/13)*x2 + (-7/26)*x3 + (5/26)*x4 + (1/26)*x5 + (14/13)*x6 + (10/13)*x7 + (6/13)*x8 + (-1/13)*x9 + (27/26)*x10 + (-33/26)*x11) ; origin=(2, 2)
r35 = relu((-70299/63296)*1 + (1)*x0 + (1653/989)*x1 + (1744/989)*x2 + (-7211/989)*x3 + (-1358/989)*x4 + (3215/989)*x5 + (26/989)*x6 + (-1211/989)*x7 + (4105/989)*x8 + (-3436/989)*x9 + (5072/989)*x10 + (3736/989)*x11 + (-170/989)*r13 + (-1536/989)*r28 + (-272/989)*r31) ; origin=(2, 3)
r41 = relu((3155/2816)*1 + (1)*x0 + (23/11)*x1 + (19/44)*x2 + (-4/11)*x3 + (17/22)*x4 + (-1/44)*x5 + (-51/44)*x6 + (-7/44)*x7 + (7/22)*x8 + (-9/11)*x9 + (-3/22)*x10 + (9/11)*x11) ; origin=(2, 9)
r42 = relu((-7799/18048)*1 + (1)*x0 + (245/564)*x1 + (52/47)*x2 + (-1403/2256)*x3 + (271/752)*x4 + (245/376)*x5 + (-79/2256)*x6 + (-1009/1128)*x7 + (1367/2256)*x8 + (-40/141)*x9 + (55/752)*x10 + (331/564)*x11 + (-70/47)*r15 + (-15/47)*r18 + (-7/47)*r27 + (-2/47)*r28) ; origin=(2, 12)
r43 = relu((-11347/192704)*1 + (1)*x0 + (-725/3011)*x1 + (47
... [6038 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The output reduces exactly to 37 ReLU terms. I’ll tighten their bounds over the full box with LP relaxations, then solve the reduced network as a MILP.

```python
# WHY: Compute whole-domain LP bounds and construct a global MILP; its optimum and witness are permitted exact/bounding analysis.
import pickle, time
import numpy as np
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
import importlib.util

with open("/work/reduced.pkl", "rb") as f:
    model = pickle.load(f)
nodes, output = model["nodes"], model["output"]
ids = list(range(12)) + [n["id"] for n in nodes]
pos = {j: i for i, j in enumerate(ids)}
N = len(ids)
def affine(expr):
    a = np.zeros(N)
    for j, v in expr.items():
        if j != -1:
            a[pos[j]] = float(v)
    return a, float(expr.get(-1, 0))

# Triangular LP relaxations are added in topological order.
lb = np.r_[np.full(12, -1.), np.zeros(N-12)]
ub = np.r_[np.ones(12), [float(model["bounds"][j][1]) for j in ids[12:]]]
A, rhs, pre = [], [], []
lp_opts = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
for n in nodes:
    a, b = affine(n["expr"])
    kwargs = dict(A_ub=np.array(A) if A else None,
                  b_ub=np.array(rhs) if A else None,
                  bounds=list(zip(lb, ub)), method="highs", options=lp_opts)
    rmin = linprog(a, **kwargs)
    rmax = linprog(-a, **kwargs)
    assert rmin.success and rmax.success, (rmin.message, rmax.message)
    low, high = rmin.fun+b, -rmax.fun+b
    pad = 1e-8 * max(1., abs(low), abs(high))
    low, high = low-pad, high+pad
    pre.append((low, high))
    p = pos[n["id"]]
    ub[p] = max(0., high)
    if high <= 0:
        ub[p] = 0.
    elif low >= 0:
        lb[p] = low
        row = a.copy(); row[p] -= 1
        A += [row, -row]; rhs += [-b, b]
    else:
        row = a.copy(); row[p] -= 1
        A.append(row); rhs.append(-b)
        slope = high/(high-low)
        row = -slope*a; row[p] += 1
        A.append(row); rhs.append(slope*(b-low))
    print(f"r{n['id']}: [{low:.12g}, {high:.12g}]")

c, constant = affine(output)
relax = linprog(-c, A_ub=np.array(A), b_ub=np.array(rhs),
                bounds=list(zip(lb, ub)), method="highs", options=lp_opts)
print("Global LP upper bound:", -relax.fun + constant)
# Scale each hidden variable by its LP upper bound.
scales = np.r_[np.ones(12), np.maximum(ub[12:], 1e-6)]
unstable = [i for i,(l,u) in enumerate(pre) if l < 0 < u]
binary_pos = {i: N+k for k,i in enumerate(unstable)}
NV = N+len(unstable)
rows, lower, upper = [], [], []
def add(row, lo=-np.inf, hi=np.inf):
    rows.append(row); lower.append(lo); upper.append(hi)
for i,n in enumerate(nodes):
    a,b = affine(n["expr"])
    a = a*scales
    p = pos[n["id"]]
    l,u = pre[i]
    if u <= 0:
        continue
    if l >= 0:
        row = np.zeros(NV); row[:N] = a; row[p] -= scales[p]
        add(row, -b, -b)
    else:
        z = binary_pos[i]
        row = np.zeros(NV); row[:N] = a; row[p] -= scales[p]
        add(row, hi=-b)
        row = -row; row[z] = -l
        add(row, hi=b-l)
        row = np.zeros(NV); row[p] = scales[p]; row[z] = -u
        add(row, hi=0.)
# Normalize constraints for numerical conditioning.
AA = np.array(rows)
LL, UU = np.array(lower), np.array(upper)
row_scales = np.maximum(1., np.max(np.abs(AA), axis=1))
AA /= row_scales[:,None]; LL /= row_scales; UU /= row_scales
cc = np.r_[-c*scales, np.zeros(len(unstable))]
vl = np.r_[lb/scales, np.zeros(len(unstable))]
vu = np.r_[ub/scales, np.ones(len(unstable))]
integ = np.r_[np.zeros(N, dtype=int), np.ones(len(unstable), dtype=int)]
np.savez("/work/milp_model.npz", A=AA, lower=LL, upper=UU, c=cc,
         vl=vl, vu=vu, integrality=integ, scales=scales, pre=np.array(pre),
         ids=np.array(ids), unstable=np.array(unstable), constant=np.array(constant))
print("Variables:", NV, "binary:", len(unstable))
t0 = time.time()
res = milp(cc, integrality=integ, bounds=Bounds(vl,vu),
           constraints=LinearConstraint(csr_matrix(AA), LL, UU),
           options={"time_limit": 120., "mip_rel_gap": 1e-10, "disp": True})
print("Elapsed:", time.time()-t0)
print(res)
if res.x is not None:
    np.savez("/work/milp_result.npz", solution=res.x,
             maximum=np.array([-res.fun+constant]),
             dual_bound=np.array([-res.mip_dual_bound+constant]))
    print("Witness:", res.x[:12].tolist())
    print("Objective:", -res.fun+constant)
print("Other solver modules:", {n: importlib.util.find_spec(n) is not None
                                for n in ("highspy", "gurobipy", "pyscipopt", "z3")})
```

> **Reviewer note on this step (code): allowed.** LP bound tightening and a global MILP over the full box are symbolic analysis.

**Test harness** (ran the program)

~~~~text
Running HiGHS 1.12.0 (git hash: 4f96ee8): Copyright (c) 2025 HiGHS under MIT licence terms
MIP has 90 rows; 79 cols; 932 nonzeros; 30 integer variables (30 binary)
Coefficient ranges:
  Matrix  [1e-08, 1e+00]
  Cost    [4e-05, 3e+01]
  Bound   [4e-01, 1e+00]
  RHS     [9e-03, 1e+00]
WARNING: Problem has some excessively small costs
Presolving model
89 rows, 71 cols, 927 nonzeros  0s
88 rows, 71 cols, 915 nonzeros  0s
Presolve reductions: rows 88(-2); columns 71(-8); nonzeros 915(-17) 

Solving MIP model with:
   88 rows
   71 cols (29 binary, 0 integer, 0 implied int., 42 continuous, 0 domain fixed)
   915 nonzeros

Src: B => Branching; C => Central rounding; F => Feasibility pump; H => Heuristic;
     I => Shifting; J => Feasibility jump; L => Sub-MIP; P => Empty MIP; R => Randomized rounding;
     S => Solve LP; T => Evaluate node; U => Unbounded; X => User solution; Y => HiGHS solution;
     Z => ZI Round; l => Trivial lower; p => Trivial point; u => Trivial upper; z => Trivial zero

        Nodes      |    B&B Tree     |            Objective Bounds              |  Dynamic Constraints |       Work      
Src  Proc. InQueue |  Leaves   Expl. | BestBound       BestSol              Gap |   Cuts   InLp Confl. | LpIters     Time

 J       0       0         0   0.00%   -inf            -0.920098491       Large        0      0      0         0     0.0s
         0       0         0   0.00%   -146.9654744    -0.920098491       Large        0      0      0        82     0.0s
 L       0       0         0   0.00%   -146.9654744    -17.08060484     760.42%      115     13      3        96     1.8s
 T      88       2        42  97.85%   -41.76212617    -17.08062077     144.50%      189      9    105      8448     6.7s
        89       0        43 100.00%   -17.08062077    -17.08062077       0.00%      190      9    105      8502     6.7s

Solving report
  Status            Optimal
  Primal bound      -17.0806207679
  Dual bound        -17.0806207679
  Gap               0% (tolerance: 0%)
  P-D integral      328.871009705
  Solution status   feasible
                    -17.0806207679 (objective)
                    0 (bound viol.)
                    2.13543765288e-07 (int. viol.)
                    0 (row viol.)
  Timing            6.69
  Max sub-MIP depth 5
  Nodes             89
  Repair LPs        0
  LP iterations     8502
                    1695 (strong br.)
                    14 (separation)
                    5671 (heuristics)
r13: [-9.72702217332, 11.4494486439]
r15: [-5.72693458108, 4.84449410489]
r18: [-12.7421876274, 11.9244792941]
r27: [-9.25260425919, 8.99739592586]
r28: [-44.1041671077, 41.2291671077]
r31: [-11.144301582, 10.0321692291]
r32: [-7.84049487007, 4.49283862007]
r34: [-8.70312508703, 6.98918277934]
r35: [-36.6077080725, -0.113719300253]
r41: [-6.97052566029, 9.21129270575]
r42: [-7.89737739159, 0.00177312861916]
r43: [-9.40664586068, -0.0373525296466]
r44: [-42.4718754247, 36.3281254247]
r45: [-7.900390704, 4.43294278734]
r49: [-
... [1735 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The MILP found an optimum near a dyadic point, but its integer-feasibility tolerance is too loose for submission. I’ll solve its complete activation region as an LP and recover an exact rational optimum.

```python
# WHY: Optimize the full activation region returned by the MILP, then recover and verify an exact rational LP optimum.
import pickle
import numpy as np
import sympy as sp
from fractions import Fraction as F
from scipy.optimize import linprog

with open("/work/reduced.pkl", "rb") as f:
    model = pickle.load(f)
P = np.load("/work/milp_model.npz")
R = np.load("/work/milp_result.npz")
N = len(P["ids"])
binary = dict(zip(P["unstable"].tolist(), np.rint(R["solution"][N:]).astype(int).tolist()))
forms = {i: {i: F(1)} for i in range(12)}
ineqs, labels, states = [], [], []
def add_scaled(out, expr, s):
    for j, v in expr.items():
        out[j] = out.get(j, F(0)) + s*v
        if not out[j]:
            del out[j]
def substitute(expr):
    out = {-1: expr[-1]} if -1 in expr else {}
    for j,v in expr.items():
        if j != -1:
            add_scaled(out, forms[j], v)
    return out
for i,n in enumerate(model["nodes"]):
    l,u = P["pre"][i]
    active = binary.get(i, int(l >= 0))
    expr = substitute(n["expr"])
    # All inequalities are represented as a*x <= b.
    row = [expr.get(j, F(0)) for j in range(12)]
    b = -expr.get(-1, F(0))
    if active:
        row = [-v for v in row]; b = -b
        forms[n["id"]] = expr
    else:
        forms[n["id"]] = {}
    ineqs.append((row,b)); labels.append(f"r{n['id']} {'active' if active else 'inactive'}")
    states.append(active)
for j in range(12):
    for sign in (-1,1):
        row = [F(0)]*12; row[j] = F(sign)
        ineqs.append((row,F(1))); labels.append(f"box x{j} sign {sign}")
obj = substitute(model["output"])
c = np.array([-float(obj.get(j,0)) for j in range(12)])
A = np.array([[float(v) for v in row] for row,b in ineqs])
b = np.array([float(b) for row,b in ineqs])
row_scale = np.maximum(1., np.max(np.abs(A),axis=1))
res = linprog(c, A_ub=A/row_scale[:,None], b_ub=b/row_scale,
              bounds=[(None,None)]*12, method="highs",
              options={"primal_feasibility_tolerance":1e-10,
                       "dual_feasibility_tolerance":1e-10})
assert res.success, res.message
print("Region LP maximum:", -res.fun+float(obj.get(-1,0)))
print("Region LP maximiser:", res.x.tolist())

# The LP dual identifies a basis of active constraints.
dual_support = list(np.flatnonzero(np.abs(res.ineqlin.marginals) > 1e-10))
active_rows = list(np.flatnonzero(np.abs(A@res.x-b) < 1e-7))
basis = []
for i in dual_support + active_rows:
    if i in basis:
        continue
    trial = sp.Matrix([ineqs[k][0] for k in basis+[i]])
    if trial.rank() > len(basis):
        basis.append(i)
    if len(basis) == 12:
        break
assert len(basis) == 12
B = sp.Matrix([ineqs[i][0] for i in basis])
bb = sp.Matrix([ineqs[i][1] for i in basis])
xq = B.inv()*bb
slacks = [sp.Rational(bi)-sum(sp.Rational(v)*xx for v,xx in zip(row,xq))
          for row,bi in ineqs]
assert min(slacks) >= 0, min(slacks)
g = sp.Matrix([obj.get(j,F(0)) for j in range(12)])
dual = B.T.inv()*g
print("Basis labels:", [labels[i] for i in basis])
print("Exact regional dual multipliers:", list(dual))
assert min(dual) >= 0, "Selected basis did not yield a dual certificate"
Mq = sp.Rational(obj.get(-1,F(0))) + (bb.T*dual)[0]
print("Exact regional maximiser:", list(xq))
print("Exact regional optimum:", Mq, "=", float(Mq))
print("Exact regional primal/dual certificate verified.")
with open("/work/region_certificate.pkl", "wb") as f:
    pickle.dump({"x": xq, "maximum": Mq, "states": states, "basis": basis,
                 "dual": dual, "ineqs": ineqs, "objective": obj}, f)
np.savez("/work/region_candidate.npz",
         maximiser=np.array([float(v) for v in xq],dtype=np.float64),
         maximum=np.array([float(Mq)],dtype=np.float64))
```

> **Reviewer note on this step (code): allowed.** It solves the LP of the activation region the MILP returned and certifies the exact optimum, without a region built around a chosen point.

**Test harness** (ran the program)

~~~~text
Region LP maximum: 15.291748046867724
Region LP maximiser: [0.8124999999999994, -0.796875, -0.07812499999999922, -0.5468749999999992, -0.29687500000000017, 0.3437500000000009, -0.5625000000000004, -0.3124999999999988, -0.45312499999999917, 0.21875000000000094, 0.26562499999999994, -0.6562499999999991]
Basis labels: ['r15 inactive', 'r18 inactive', 'r27 inactive', 'r28 inactive', 'r34 inactive', 'r41 inactive', 'r49 inactive', 'r55 inactive', 'r69 inactive', 'r71 inactive', 'r79 inactive', 'r82 inactive']
Exact regional dual multipliers: [230429808291/30483712, 43205918121/26673248, 10087109999/13336624, 92202610951/426771968, 93643125797/80019744, 2028340745167/320078976, 5039087895/3334156, 76816132285/15241856, 40331416285/80019744, 46102354777/53346496, 4724139941359/640157952, 19199958585/26673248]
Exact regional maximiser: [13/16, -51/64, -5/64, -35/64, -19/64, 11/32, -9/16, -5/16, -29/64, 7/32, 17/64, -21/32]
Exact regional optimum: 62635/4096 = 15.291748046875
Exact regional primal/dual certificate verified.

[passes left 50 of 50; replies left 85 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 6: Astra

The regional LP has the exact optimum \(62635/4096\) at a dyadic point. I’ll now certify a global upper bound using monotone structure and LPs, avoiding the MILP’s integrality tolerance.

```python
# WHY: Certify global bounds using exact rational weak-duality certificates and enumerate the remaining nonlinear branches over the entire box.
import pickle, itertools, time
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog

with open("/work/reduced.pkl", "rb") as f:
    model = pickle.load(f)
nodes, output = model["nodes"], model["output"]
primitive = [n for n in nodes if all(j < 12 for j in n["expr"])]
special = [n for n in nodes if n not in primitive]
pids = {n["id"] for n in primitive}
sids = {n["id"] for n in special}
# Verify the monotonicity needed for the branch formulation.
for n in special:
    for j,v in n["expr"].items():
        if j in pids:
            assert v <= 0, (n["id"],j,v)
        if j in sids:
            assert v >= 0, (n["id"],j,v)
assert not (pids & set(output))
assert all(output.get(j,F(0)) >= 0 for j in sids)

baseids = list(range(12)) + [n["id"] for n in primitive]
bp = {j:i for i,j in enumerate(baseids)}
K = len(baseids)
blo = [F(-1)]*12 + [F(0)]*len(primitive)
bhi = [F(1)]*12
for n in primitive:
    hi = n["expr"].get(-1,F(0)) + sum(abs(v) for j,v in n["expr"].items() if j != -1)
    bhi.append(max(F(0),hi))
BA, BB = [], []
for n in primitive:
    row = [F(0)]*K
    for j,v in n["expr"].items():
        if j != -1:
            row[bp[j]] = v
    row[bp[n["id"]]] = -1
    BA.append(row); BB.append(-n["expr"].get(-1,F(0)))

def solve_certified(c, const, A, b, lo, hi):
    # For any nonnegative lambda, exact weak duality gives:
    # c*v <= lambda*b + max_box (c-A.T*lambda)*v.
    Af = np.array(A,dtype=float)
    bf = np.array(b,dtype=float)
    scale = np.maximum(1., np.max(np.abs(Af),axis=1))
    res = linprog(-np.array(c,dtype=float),
                  A_ub=Af/scale[:,None], b_ub=bf/scale,
                  bounds=[(float(l),float(u)) for l,u in zip(lo,hi)],
                  method="highs",
                  options={"primal_feasibility_tolerance":1e-9,
                           "dual_feasibility_tolerance":1e-9})
    if not res.success:
        return res, None, None
    lam = [F(max(0.,float(-m/s))).limit_denominator(10**10)
           for m,s in zip(res.ineqlin.marginals,scale)]
    residual = list(c)
    certificate = const
    for row,bi,lm in zip(A,b,lam):
        if not lm:
            continue
        certificate += lm*bi
        for i,v in enumerate(row):
            if v:
                residual[i] -= lm*v
    certificate += sum(r*(h if r >= 0 else l)
                       for r,l,h in zip(residual,lo,hi))
    return res, certificate, lam

# Bound each special node using certified upper bounds of its parents.
caps, cap_certificates = {}, {}
for n in special:
    c = [F(0)]*K
    const = n["expr"].get(-1,F(0))
    for j,v in n["expr"].items():
        if j == -1:
            continue
        if j in sids:
            const += v*caps[j]
        else:
            c[bp[j]] += v
    res, bound, lam = solve_certified(c,const,BA,BB,blo,bhi)
    assert bound is not None, res.message
    if bound <= 0:
        cap = F(0)
    else:
        # Outward rounding keeps all subsequent bounds exact and compact.
        denominator = 2**42
        cap = F(-((-bound.numerator*denominator)//bound.denominator), denominator)
    caps[n["id"]] = cap
    cap_certificates[n["id"]] = {"upper":bound, "lambda":lam}
    print(f"r{n['id']}: certified preactivation upper {float(bound):.15g}, cap {float(cap):.15g}")

live = [n for n in special if caps[n["id"]] > 0]
print("Live special nodes:", [n["id"] for n in live])
assert len(live) <= 12
allids = baseids + [n["id"] for n in live]
ap = {j:i for i,j in enumerate(allids)}
V = len(allids)
lo = blo + [F(0)]*len(live)
hi = bhi + [caps[n["id"]] for n in live]
baseA = [row+[F(0)]*len(live) for row in BA]
c = [output.get(j,F(0)) for j in allids]
const = output.get(-1,F(0))
branch_rows, branch_rhs = [], []
for n in live:
    # Active branch: q <= preactivation. Inactive branch: q = 0.
    row = [F(0)]*V
    row[ap[n["id"]]] = F(1)
    for j,v in n["expr"].items():
        if j != -1 and j in ap:
            row[ap[j]] -= v
        elif j != -1:
            assert j in caps and caps[j] == 0
    branch_rows.append(row)
    branch_rhs.append(n["expr"].get(-1,F(0)))

t0 = time.time()
certificates, failed = [], []
best_value, best_bits, best_witness = -np.inf, None, None
for bits in itertools.product((0,1),repeat=len(live)):
    A, b = list(baseA), list(BB)
    upper = list(hi)
    for k,bit in enumerate(bits):
        if bit:
            A.append(branch_rows[k]); b.append(branch_rhs[k])
        else:
            upper[K+k] = F(0)
    res, bound, lam = solve_certified(c,const,A,b,lo,upper)
    if bound is None:
        failed.append((bits,res.status,res.message))
        continue
    value = -res.fun+float(const)
    certificates.append((bits,bound,lam))
    if value > best_value:
        best_value, best_bits, best_witness = value, bits, res.x[:12].copy()

print("LP branches:", len(certificates), "failed:",len(failed), "elapsed:",time.time()-t0)
if failed:
    print("Failures:", failed[:10])
assert not failed, "Every branch must have a rational upper-bound certificate"
global_upper = max(b for _,b,_ in certificates)
with open("/work/region_certificate.pkl", "rb") as f:
    region = pickle.load(f)
lower = F(str(region["maximum"]))
print("Best LP objective:", best_value)
print("Best branch:", best_bits)
print("LP witness:", best_witness.tolist())
print("Exact feasible lower bound:", lower)
print("Certified global upper bound (decimal):", float(global_upper))
print("Certified bracket width:", float(global_upper-lower))
assert global_upper >= lower
assert global_upper-lower < F(1,10**7)
with open("/work/global_certificate.pkl","wb") as f:
    pickle.dump({"caps":caps, "cap_certificates":cap_certificates,
                 "branch_certificates":certificates, "global_upper":global_upper,
                 "exact_lower":lower, "live_nodes":[n["id"] for n in live]},f)
```

> **Reviewer note on this step (code): allowed.** It proves global bounds by branching over activation patterns on the full box, with weak-duality certificates.

**Test harness** (ran the program)

~~~~text
r35: certified preactivation upper -0.113719666329626, cap 0
r42: certified preactivation upper 0.00177304964539007, cap 0.00177304964540781
r43: certified preactivation upper -0.0373526237130521, cap 0
r52: certified preactivation upper -0.508908371040724, cap 0
r53: certified preactivation upper -0.340891308446455, cap 0
r57: certified preactivation upper -1.36053392041172, cap 0
r58: certified preactivation upper -2.30731754658385, cap 0
r59: certified preactivation upper 0.00172117039588641, cap 0.00172117039596742
r66: certified preactivation upper 0, cap 0
r78: certified preactivation upper 0.00137362637364012, cap 0.00137362637383376
r80: certified preactivation upper 0.00128040973112677, cap 0.00128040973118004
r83: certified preactivation upper 0.0555555555561114, cap 0.0555555555561114
r95: certified preactivation upper 0.00190114068450877, cap 0.00190114068459479
r104: certified preactivation upper -0.109314102563976, cap 0
r108: certified preactivation upper 0.00880088008933752, cap 0.00880088008943858
r111: certified preactivation upper 0.0559440559469434, cap 0.0559440559470659
r112: certified preactivation upper 0.0224719101135194, cap 0.0224719101136088
Live special nodes: [42, 59, 78, 80, 83, 95, 108, 111, 112]
LP branches: 50 failed: 462 elapsed: 3.280959129333496
Failures: [((0, 0, 0, 0, 1, 0, 1, 0, 0), 2, 'The problem is infeasible. (HiGHS Status 8: model_status is Infeasible; primal_status is None)'), ((0, 0, 0, 0, 1, 0, 1, 0, 1), 2, 'The problem is infeasible. (HiGHS Status 8: model_status is Infeasible; primal_status is None)'), ((0, 0, 0, 0, 1, 0, 1, 1, 0), 2, 'The problem is infeasible. (HiGHS Status 8: model_status is Infeasible; primal_status is None)'), ((0, 0, 0, 0, 1, 0, 1, 1, 1), 2, 'The problem is infeasible. (HiGHS Status 8: model_status is Infeasible; primal_status is None)'), ((0, 0, 0, 0, 1, 1, 1, 0, 0), 2, 'The problem is infeasible. (HiGHS Status 8: model_status is Infeasible; primal_status is None)'), ((0, 0, 0, 0, 1, 1, 1, 0, 1), 2, 'The problem is infeasible. (HiGHS Status 8: model_status is Infeasible; primal_status is None)'), ((0, 0, 0, 0, 1, 1, 1, 1, 0), 2, 'The problem is infeasible. (HiGHS Status 8: model_status is Infeasible; primal_status is None)'), ((0, 0, 0, 0, 1, 1, 1, 1, 1), 2, 'The problem is infeasible. (HiGHS Status 8: model_status is Infeasible; primal_status is None)'), ((0, 0, 0, 1, 0, 0, 0, 0, 1), 2, 'The problem is infeasible. (HiGHS Status 8: model_status is Infeasible; primal_status is None)'), ((0, 0, 0, 1, 0, 0, 0, 1, 0), 2, 'The problem is infeasible. (HiGHS Status 8: model_status is Infeasible; primal_status is None)')]

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 156, in <module>
    assert not failed, "Every branch must have a rational upper-bound certificate"
           ^^^^^^^^^^
AssertionError: Every branch must have a rational upper-bound certificate

[exit code 1]
[passes left 50 of 50; replies left 84 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 7: Astra

The bounds eliminate eight nonlinear terms. Of the remaining 512 branch LPs, the solver marked 462 infeasible; I’ll certify those exclusions with rational weak-duality checks before accepting the global bound.

```python
# WHY: Complete the global proof by certifying infeasible branches as well as feasible-branch upper bounds, using exact rational arithmetic.
from pathlib import Path
code = r'''
import pickle, itertools, time
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog

with open("/work/reduced.pkl", "rb") as f:
    model = pickle.load(f)
nodes, output = model["nodes"], model["output"]
primitive = [n for n in nodes if all(j < 12 for j in n["expr"])]
special = [n for n in nodes if n not in primitive]
pids = {n["id"] for n in primitive}
sids = {n["id"] for n in special}
for n in special:
    assert all(v <= 0 for j,v in n["expr"].items() if j in pids)
    assert all(v >= 0 for j,v in n["expr"].items() if j in sids)
assert not (pids & set(output))
assert all(output.get(j,F(0)) >= 0 for j in sids)

baseids = list(range(12)) + [n["id"] for n in primitive]
bp = {j:i for i,j in enumerate(baseids)}
K = len(baseids)
blo = [F(-1)]*12 + [F(0)]*len(primitive)
bhi = [F(1)]*12 + [
    max(F(0),n["expr"].get(-1,F(0))+
        sum(abs(v) for j,v in n["expr"].items() if j != -1))
    for n in primitive]
BA, BB = [], []
for n in primitive:
    row = [F(0)]*K
    for j,v in n["expr"].items():
        if j != -1:
            row[bp[j]] = v
    row[bp[n["id"]]] = F(-1)
    BA.append(row); BB.append(-n["expr"].get(-1,F(0)))

def solve_certified(c, const, A, b, lo, hi, presolve=True):
    Af, bf = np.array(A,dtype=float), np.array(b,dtype=float)
    scale = np.maximum(1.,np.max(np.abs(Af),axis=1))
    res = linprog(-np.array(c,dtype=float),
                  A_ub=Af/scale[:,None],b_ub=bf/scale,
                  bounds=[(float(l),float(u)) for l,u in zip(lo,hi)],
                  method="highs",
                  options={"primal_feasibility_tolerance":1e-9,
                           "dual_feasibility_tolerance":1e-9,
                           "presolve":presolve})
    if not res.success:
        return res,None,None
    lam = [F(max(0.,float(-m/s))).limit_denominator(10**10)
           for m,s in zip(res.ineqlin.marginals,scale)]
    residual = list(c)
    upper = const
    for row,bi,lm in zip(A,b,lam):
        if lm:
            upper += lm*bi
            for i,v in enumerate(row):
                if v:
                    residual[i] -= lm*v
    upper += sum(r*(h if r >= 0 else l) for r,l,h in zip(residual,lo,hi))
    return res,upper,lam

caps, cap_certificates = {},{}
for n in special:
    c = [F(0)]*K
    const = n["expr"].get(-1,F(0))
    for j,v in n["expr"].items():
        if j != -1:
            if j in sids:
                const += v*caps[j]
            else:
                c[bp[j]] += v
    res,bound,lam = solve_certified(c,const,BA,BB,blo,bhi)
    assert bound is not None
    den = 2**42
    cap = F(0) if bound <= 0 else F(-((-bound.numerator*den)//bound.denominator),den)
    caps[n["id"]] = cap
    cap_certificates[n["id"]] = {"upper":bound,"lambda":lam}

live = [n for n in special if caps[n["id"]] > 0]
allids = baseids+[n["id"] for n in live]
ap = {j:i for i,j in enumerate(allids)}
V = len(allids)
lo = blo+[F(0)]*len(live)
hi = bhi+[caps[n["id"]] for n in live]
baseA = [row+[F(0)]*len(live) for row in BA]
c = [output.get(j,F(0)) for j in allids]
const = output.get(-1,F(0))
branch_rows,branch_rhs = [],[]
for n in live:
    row = [F(0)]*V
    row[ap[n["id"]]] = F(1)
    for j,v in n["expr"].items():
        if j != -1 and j in ap:
            row[ap[j]] -= v
        elif j != -1:
            assert caps[j] == 0
    branch_rows.append(row)
    branch_rhs.append(n["expr"].get(-1,F(0)))

def main():
    certificates,exclusions,unresolved = [],[],[]
    best_value,best_bits,best_witness = -np.inf,None,None
    t0 = time.time()
    for bits in itertools.product((0,1),repeat=len(live)):
        A,b,upper = list(baseA),list(BB),list(hi)
        for k,bit in enumerate(bits):
            if bit:
                A.append(branch_rows[k]); b.append(branch_rhs[k])
            else:
                upper[K+k] = F(0)
        res,bound,lam = solve_certified(c,const,A,b,lo,upper)
        if bound is None:
            # Phase I always has a feasible point. A negative upper bound on
            # -s proves every point requires positive constraint relaxation.
            slackcap = max(F(1),max(
                sum(v*(h if v >= 0 else l) for v,l,h in zip(row,lo,upper))-bi
                for row,bi in zip(A,b)))
            AS = [row+[F(-1)] for row in A]
            phase,neg_slack_bound,phase_lam = solve_certified(
                [F(0)]*V+[F(-1)],F(0),AS,b,lo+[F(0)],upper+[slackcap])
            assert neg_slack_bound is not None, phase.message
            if neg_slack_bound < 0:
                exclusions.append((bits,neg_slack_bound,phase_lam))
                continue
            # If floating-point infeasibility was inconclusive, use an
            # outward relaxation; its exact dual bound still bounds the branch.
            delta = F(1,2**30)
            relaxed_b = [bi+delta for bi in b]
            res,bound,lam = solve_certified(c,const,A,relaxed_b,lo,upper,presolve=False)
            if bound is None:
                unresolved.append((bits,str(res.message),neg_slack_bound))
                continue
            certificates.append((bits,bound,lam,delta))
        else:
            certificates.append((bits,bound,lam,F(0)))
        value = -res.fun+float(const)
        if value > best_value:
            best_value,best_bits,best_witness = value,bits,res.x[:12].copy()

    with open("/work/region_certificate.pkl","rb") as f:
        regional = pickle.load(f)
    lower = F(str(regional["maximum"]))
    global_upper = max(item[1] for item in certificates)
    proof = {"caps":caps,"cap_certificates":cap_certificates,
             "branch_certificates":certificates,"exclusions":exclusions,
             "unresolved":unresolved,"global_upper":global_upper,"exact_lower":lower,
             "live_nodes":[n["id"] for n in live]}
    with open("/work/global_certificate.pkl","wb") as f:
        pickle.dump(proof,f)
    print("Certified feasible/relaxed branches:",len(certificates))
    print("Rationally certified infeasible branches:",len(exclusions))
    print("Unresolved:",unresolved[:5],"count:",len(unresolved))
    print("Best LP objective:",best_value,"branch:",best_bits)
    print("LP witness:",best_witness.tolist())
    print("Exact lower:",lower)
    print("Certified upper:",float(global_upper))
    print("Certified bracket width:",float(global_upper-lower))
    print("Elapsed:",time.time()-t0)
    assert not unresolved
    assert len(certificates)+len(exclusions) == 2**len(live)
    assert global_upper >= lower
    assert global_upper-lower < F(1,10**7)

if __name__ == "__main__":
    main()
'''
Path("/work/global_proof.py").write_text(code)
exec(compile(code,"/work/global_proof.py","exec"))
```

> **Reviewer note on this step (code): allowed.** It completes the global proof with infeasibility certificates for branches, which is bounding analysis only.

**Test harness** (ran the program)

~~~~text
Certified feasible/relaxed branches: 50
Rationally certified infeasible branches: 462
Unresolved: [] count: 0
Best LP objective: 15.291748048617691 branch: (1, 0, 0, 1, 0, 1, 0, 0, 0)
LP witness: [0.8124999999991344, -0.7968749999991953, -0.07812500000001067, -0.5468750000003934, -0.2968749999990475, 0.3437500000009138, -0.5624999999990584, -0.31249999999969713, -0.4531250000008039, 0.21875000000052888, 0.2656249999999977, -0.6562499999998079]
Exact lower: 62635/4096
Certified upper: 15.291748048617732
Certified bracket width: 1.7427327135768118e-09
Elapsed: 9.294464111328125

[passes left 50 of 50; replies left 83 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 8: Astra

The rational certificates bound the global maximum within \(1.75\times10^{-9}\) of \(15.291748046875\). I’ll verify the certified maximiser with EXECUTE.

```execute
{"networks":["source"],"inputs":[[0.8125,-0.796875,-0.078125,-0.546875,-0.296875,0.34375,-0.5625,-0.3125,-0.453125,0.21875,0.265625,-0.65625]],"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 1 inputs x 1 networks = 1 samples.
{"source__outputs": [[15.291748046875]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 82 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 9: Astra

EXECUTE Pass 1 returned exactly \(15.291748046875\). I’ll save the independently certified point and value in the required format.

```python
# WHY: Write the certified LP answer without modifying any network weights or evaluating the network.
import numpy as np
import pickle

candidate = np.load("/work/region_candidate.npz")
maximiser = np.array(candidate["maximiser"], dtype=np.float64)
maximum = np.array(candidate["maximum"], dtype=np.float64)
with open("/work/global_certificate.pkl", "rb") as f:
    proof = pickle.load(f)
assert not proof["unresolved"]
assert float(proof["global_upper"] - proof["exact_lower"]) < 1e-7
assert maximiser.shape == (12,) and maximum.shape == (1,)
assert np.all(np.isfinite(maximiser)) and np.all(np.abs(maximiser) <= 1)
assert np.all(np.isfinite(maximum))
np.savez("/work/answer.npz", maximiser=maximiser, maximum=maximum)
print("maximiser:", maximiser.tolist())
print("maximum:", maximum.tolist())
```

> **Reviewer note on this step (code): allowed.** It writes the certified LP answer and does not evaluate the network or fit anything.

**Test harness** (ran the program)

~~~~text
maximiser: [0.8125, -0.796875, -0.078125, -0.546875, -0.296875, 0.34375, -0.5625, -0.3125, -0.453125, 0.21875, 0.265625, -0.65625]
maximum: [15.291748046875]

[passes left 49 of 50; replies left 81 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 10: Astra

I’ll check the submission’s schema.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 80 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 11: Astra

Maximum: **15.291748046875**

Maximiser:
`[0.8125, -0.796875, -0.078125, -0.546875, -0.296875, 0.34375, -0.5625, -0.3125, -0.453125, 0.21875, 0.265625, -0.65625]`

EXECUTE Pass 1 returned this value. `global_proof.py` certified optimality within \(1.75\times10^{-9}\), below the required tolerance. CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
