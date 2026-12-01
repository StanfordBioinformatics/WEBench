# Conversation: Find a network's largest output (spike finished in layer 2), case 03

| | |
|---|---|
| Task | [Find a network's largest output](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 9 |
| Test runs used | 1 of 50 |
| Thinking time | 5 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used exact rational arithmetic to propagate every unit back to x. It merged units whose rows were proportional, using ReLU(-z)=ReLU(z)-z, and pruned to the 17 nodes the output needs. This exposed y = c + a·x + gain·relu(1/2 − Σ q_i|A_i x + b_i|), i.e. one L1 tent from 12 layer-1 hinges passed through a positive relay chain. It solved an LP over the box for the tent branch, compared it with the affine branch's maximum, solved A x + b = 0 exactly for the maximiser, and certified M = 215533/16384 with an exact dual certificate.

**Rule check (followed the rules):** The solver reduced the network exactly from its weights, solved a global LP over the box and certified the optimum with an exact dual certificate. The network was run only through EXECUTE, and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for structure, then use algebraic analysis or global optimization over the box. I won’t evaluate the network at individual inputs outside EXECUTE.

```python
# WHY: Inspect the supplied weight tensors and their sparsity; this does not evaluate the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    A, b = W[f"W{k}"], W[f"b{k}"]
    print(f"Layer {k}: W {A.shape}, range [{A.min()}, {A.max()}], nonzero {np.count_nonzero(A)}; "
          f"b range [{b.min()}, {b.max()}], nonzero {np.count_nonzero(b)}")
    print("  weight unique:", np.unique(A)[:50], "count", len(np.unique(A)))
    print("  bias:", b)
print("W7:", W["W7"])
print("W1:", W["W1"])
```


I’ll first inspect the weight structure without evaluating the network at any inputs.

```python
# WHY: Inspect tensor sparsity and values to identify an algebraic or global-optimization approach.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1, 8):
    A, b = W[f"W{k}"], W[f"b{k}"]
    print(f"Layer {k}: shape={A.shape}, range=({A.min()}, {A.max()}), nonzeros={np.count_nonzero(A)}")
    print("Unique weights:", np.unique(A)[:50], "count:", len(np.unique(A)))
    print("Bias:", b)
print("W7:", W["W7"])
print("W1:", W["W1"])
```

> **Reviewer note on this step (code): allowed.** These blocks only inspect weights, and the harness ran neither of them.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights first, without evaluating the network at any inputs.

```python
# WHY: Inspect tensor sparsity and values to identify an algebraic or global-optimization approach.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1, 8):
    A, b = W[f"W{k}"], W[f"b{k}"]
    print(f"Layer {k}: shape={A.shape}, range=({A.min()}, {A.max()}), nonzeros={np.count_nonzero(A)}")
    print("Unique weights:", np.unique(A)[:50], "count:", len(np.unique(A)))
    print("Bias:", b)
print("W7:", W["W7"])
print("W1:", W["W1"])
```

> **Reviewer note on this step (code): allowed.** This is weight-only inspection with no input evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4', 'W5', 'b5', 'W6', 'b6', 'W7', 'b7']
Layer 1: shape=(64, 12), range=(-13.75, 11.5), nonzeros=748
Unique weights: [-13.75   -11.75   -11.5    -10.75   -10.5     -9.75    -9.25    -9.
  -8.      -5.875   -5.75    -5.25    -5.125   -5.      -4.875   -4.75
  -4.6875  -4.625   -4.5     -4.25    -4.      -3.75    -3.6875  -3.5625
  -3.5     -3.4375  -3.375   -3.25    -3.125   -3.      -2.9375  -2.875
  -2.75    -2.6875  -2.625   -2.5625  -2.5     -2.375   -2.25    -2.1875
  -2.125   -2.0625  -2.      -1.9375  -1.875   -1.8125  -1.75    -1.6875
  -1.625   -1.5625] count: 149
Bias: [ 1.34375000e+00  1.79296875e+00 -1.21093750e-01 -2.01367188e+00
 -3.57421875e-01 -7.83203125e+00  6.05468750e-02 -1.76171875e+00
 -9.76562500e-04  3.08593750e-01  4.10156250e-02 -8.80468750e+00
  9.76562500e-04  3.54296875e+00  7.14843750e-01  3.09765625e+00
 -1.95312500e-03  3.65039062e+00  3.53515625e-01  2.89062500e-01
 -5.82031250e-01 -7.74414062e-01 -1.76171875e+00  9.57031250e-02
  9.31640625e-01 -2.01562500e+00 -8.96484375e-01  1.20800781e+00
 -1.73632812e+00 -2.89062500e-01  1.45507812e-01 -2.01367188e+00
 -1.21093750e-01 -2.68750000e+00 -2.36328125e-01  7.07031250e-01
  4.78515625e-02 -1.45507812e-01 -1.20800781e+00  1.49101562e+01
  3.47265625e+00 -4.78515625e-02  1.77148438e+00  2.01562500e+00
 -3.65039062e+00 -1.41406250e+00  4.72656250e-01  4.02734375e+00
 -8.85742188e-01  2.41601562e+00  7.83203125e+00 -4.10156250e-02
 -1.56640625e+01  1.64062500e-01 -1.23437500e+00 -2.68750000e+00
  4.40234375e+00 -3.72753906e+00  1.54882812e+00  4.65820312e-01
  4.40429688e-01 -4.65820312e-01  3.72753906e+00 -8.96484375e-01]
Layer 2: shape=(64, 64), range=(-76.0, 76.0), nonzeros=2906
Unique weights: [-76.   -40.   -38.   -36.   -34.   -32.   -30.   -28.   -24.   -22.
 -21.   -20.   -19.   -18.   -16.   -14.   -13.   -12.   -11.   -10.
  -9.    -8.    -7.5   -7.    -6.5   -6.    -5.5   -5.    -4.5   -4.25
  -4.    -3.75  -3.5   -3.    -2.75  -2.5   -2.25  -2.    -1.75  -1.5
  -1.25  -1.    -0.75  -0.5   -0.25  -0.     0.25   0.5    0.75   1.  ] count: 89
Bias: [ -2.23632812 -17.73828125 -13.12890625  -3.48632812  18.82421875
 -12.31835938 -13.38671875 -26.7734375  -14.2578125    3.41015625
   2.45898438 -17.84960938   0.85253906  -5.06640625  35.69921875
   3.28222656 -18.42382812  -5.49023438   8.86230469   0.8359375
 -17.72460938  21.9609375    1.11816406  17.73828125   1.47167969
   6.96484375 -17.55664062   6.15917969  -1.70507812  18.82421875
  -2.23632812  -0.20898438  -4.91796875  35.69921875   9.21191406
   4.3984375    0.20898438  -5.49023438  13.9453125   -9.21191406
   2.45898438   3.56445312  26.7734375   -2.94335938  10.40039062
  -2.19921875   8.77832031   2.53320312   6.15917969  -8.77832031
   8.86914062   0.5          8.86230469   5.06640625 -41.6015625
  -6.96484375  14.2578125  -10.40039062 -13.12890625   4.3984375
  -6.97265625  -5.88671875   3.48242188  -9.41210938]
Layer 3: shape=(64, 64), rang
... [13653 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Many rows appear to be scaled copies or opposites. I’ll check these identities exactly; paired ReLUs may cancel into affine expressions.

```python
# WHY: Identify exact proportional preactivation rows, a weight-only algebraic simplification.
import numpy as np
from fractions import Fraction

def groups(A):
    out = {}
    for i, row in enumerate(A):
        nz = np.flatnonzero(row)
        if not len(nz):
            key, scale = tuple(row), 1.
        else:
            scale = row[nz[0]]
            key = tuple(Fraction(float(v))/Fraction(float(scale)) for v in row)
        out.setdefault(key, []).append((i, scale))
    return out

for k in range(1,7):
    A = np.column_stack((W[f"W{k}"], W[f"b{k}"]))
    G = groups(A)
    print(f"\nLayer {k}: {len(G)} distinct rows up to signed scaling")
    for vals in G.values():
        i, s = vals[0]
        print(" representative", i, "members/relative scales", [(j, float(t/s)) for j,t in vals])
```

> **Reviewer note on this step (code): allowed.** It groups proportional weight rows exactly, using weights alone.

**Test harness** (ran the program)

~~~~text

Layer 1: 24 distinct rows up to signed scaling
 representative 0 members/relative scales [(0, 1.0), (33, -2.0), (55, -2.0)]
 representative 1 members/relative scales [(1, 1.0), (26, -0.5), (63, -0.5)]
 representative 2 members/relative scales [(2, 1.0), (6, -0.5), (32, 1.0)]
 representative 3 members/relative scales [(3, 1.0), (31, 1.0), (47, -2.0)]
 representative 4 members/relative scales [(4, 1.0), (14, -2.0)]
 representative 5 members/relative scales [(5, 1.0), (50, -1.0), (52, 2.0)]
 representative 7 members/relative scales [(7, 1.0), (22, 1.0), (60, -0.25)]
 representative 8 members/relative scales [(8, 1.0), (12, -1.0), (16, 2.0)]
 representative 9 members/relative scales [(9, 1.0), (54, -4.0)]
 representative 10 members/relative scales [(10, 1.0), (51, -1.0), (53, 4.0)]
 representative 11 members/relative scales [(11, 1.0), (56, -0.5)]
 representative 13 members/relative scales [(13, 1.0), (42, 0.5), (48, -0.25)]
 representative 15 members/relative scales [(15, 1.0), (21, -0.25), (58, 0.5)]
 representative 17 members/relative scales [(17, 1.0), (44, -1.0)]
 representative 18 members/relative scales [(18, 1.0), (35, 2.0), (45, -4.0)]
 representative 19 members/relative scales [(19, 1.0), (29, -1.0)]
 representative 20 members/relative scales [(20, 1.0), (30, -0.25), (37, 0.25)]
 representative 23 members/relative scales [(23, 1.0), (36, 0.5), (41, -0.5)]
 representative 24 members/relative scales [(24, 1.0), (59, 0.5), (61, -0.5)]
 representative 25 members/relative scales [(25, 1.0), (43, -1.0)]
 representative 27 members/relative scales [(27, 1.0), (38, -1.0), (49, 2.0)]
 representative 28 members/relative scales [(28, 1.0), (40, -2.0)]
 representative 34 members/relative scales [(34, 1.0), (46, -2.0)]
 representative 39 members/relative scales [(39, 1.0), (57, -0.25), (62, 0.25)]

Layer 2: 22 distinct rows up to signed scaling
 representative 0 members/relative scales [(0, 1.0), (22, -0.5), (30, 1.0)]
 representative 1 members/relative scales [(1, 1.0), (23, -1.0), (50, -0.5)]
 representative 2 members/relative scales [(2, 1.0), (15, -0.25), (58, 1.0)]
 representative 3 members/relative scales [(3, 1.0), (38, -4.0), (60, 2.0)]
 representative 4 members/relative scales [(4, 1.0), (29, 1.0), (63, -0.5)]
 representative 5 members/relative scales [(5, 1.0), (27, -0.5), (48, -0.5)]
 representative 6 members/relative scales [(6, 1.0), (7, 2.0), (42, -2.0)]
 representative 8 members/relative scales [(8, 1.0), (41, -0.25), (56, -1.0)]
 representative 9 members/relative scales [(9, 1.0), (12, 0.25), (28, -0.5)]
 representative 10 members/relative scales [(10, 1.0), (32, -2.0), (40, 1.0)]
 representative 11 members/relative scales [(11, 1.0), (14, -2.0), (33, -2.0)]
 representative 13 members/relative scales [(13, 1.0), (47, -0.5), (53, -1.0)]
 representative 16 members/relative scales [(16, 1.0), (34, -0.5), (39, 0.5)]
 representative 17 members/relative scales [(17, 1.0), (21, -4.0), (37, 1.0)]
 representative 18 members/relative scales [(18, 
... [7662 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll use the exact identity \(\operatorname{ReLU}(-z)=\operatorname{ReLU}(z)-z\) to eliminate redundant units symbolically, then trace which nonlinear terms affect the output.

```python
# WHY: Derive an exact symbolic representation from weights, valid for every input, and prune unused terms.
import numpy as np
import sympy as sp
import pickle

Q = lambda x: sp.Rational(float(x))
H = sp.zeros(12,13)
for i in range(12):
    H[i,i+1] = 1
nodes, metadata = [], []

for k in range(1,7):
    A = sp.Matrix(W[f"W{k}"].tolist()).applyfunc(Q)
    b = sp.Matrix(W[f"b{k}"].tolist()).applyfunc(Q)
    P = A*H
    P[:,0] += b
    groups, row_info = {}, []
    for i in range(64):
        row = list(P.row(i))
        first = next((v for v in row if v != 0), None)
        if first is None:
            row_info.append(None)
            continue
        key = tuple(v/first for v in row)
        if key not in groups:
            groups[key] = (len(groups), i, first)
        g, representative, rep_first = groups[key]
        row_info.append((g, first/rep_first))
    olddim = H.cols
    G = len(groups)
    Hnew = sp.zeros(64, olddim+G)
    for key, (g, representative, _) in groups.items():
        nodes.append(list(P.row(representative)))
        metadata.append((k, representative))
    for i, info in enumerate(row_info):
        if info is None:
            continue
        g, ratio = info
        Hnew[i,olddim+g] = abs(ratio)
        if ratio < 0:
            representative = next(v[1] for v in groups.values() if v[0] == g)
            for j in range(olddim):
                Hnew[i,j] = ratio*P[representative,j]
    H = Hnew
    print("Layer", k, "symbolic ReLU groups:", G, "total:", len(nodes))

out = (sp.Matrix(W["W7"].tolist()).applyfunc(Q)*H)[0,:]
out[0] += Q(W["b7"][0])
needed = set()
def visit(j):
    if j in needed:
        return
    needed.add(j)
    for p,v in enumerate(nodes[j][13:]):
        if v:
            visit(p)
for j,v in enumerate(list(out)[13:]):
    if v:
        visit(j)
print("Output nonzero coefficients:", [(j,str(v)) for j,v in enumerate(out) if v])
print("Needed nonlinear nodes:", len(needed))
for j in sorted(needed):
    print("node", j, "layer,row", metadata[j],
          [(("constant" if p==0 else f"x{p-1}" if p<13 else f"r{p-13}"),str(v))
           for p,v in enumerate(nodes[j]) if v])
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump(dict(nodes=nodes, metadata=metadata, out=list(out), needed=sorted(needed)),f)
```

> **Reviewer note on this step (code): allowed.** It builds an exact symbolic rewrite valid on the whole domain from the weights, without any concrete input.

**Test harness** (ran the program)

~~~~text
Layer 1 symbolic ReLU groups: 24 total: 24
Layer 2 symbolic ReLU groups: 22 total: 46
Layer 3 symbolic ReLU groups: 22 total: 68
Layer 4 symbolic ReLU groups: 23 total: 91
Layer 5 symbolic ReLU groups: 23 total: 114
Layer 6 symbolic ReLU groups: 22 total: 136
Output nonzero coefficients: [(0, '-25/16384'), (1, '-85/512'), (2, '-105/256'), (3, '277/512'), (4, '-27/128'), (5, '429/512'), (6, '127/256'), (7, '-7/64'), (8, '-21/512'), (9, '413/256'), (10, '-151/256'), (11, '19/64'), (12, '471/512'), (134, '1/2')]
Needed nonlinear nodes: 17
node 3 layer,row (1, 3) [('constant', '-1031/512'), ('x0', '-31/16'), ('x1', '-15/16'), ('x2', '11/16'), ('x3', '-13/8'), ('x4', '21/8'), ('x5', '9/16'), ('x6', '-19/8'), ('x7', '-5/8'), ('x8', '-5/4'), ('x9', '5/4'), ('x10', '9/16'), ('x11', '-17/8')]
node 5 layer,row (1, 5) [('constant', '-2005/256'), ('x0', '1/4'), ('x1', '19/4'), ('x2', '3/8'), ('x3', '-9/4'), ('x4', '27/8'), ('x5', '-23/4'), ('x6', '15/8'), ('x7', '19/4'), ('x8', '11/8'), ('x9', '-1'), ('x10', '-17/8'), ('x11', '37/8')]
node 6 layer,row (1, 7) [('constant', '-451/256'), ('x0', '35/4'), ('x1', '23/2'), ('x2', '7/4'), ('x3', '5'), ('x4', '-37/4'), ('x5', '-55/4'), ('x6', '43/4'), ('x7', '2'), ('x8', '7/4'), ('x9', '-7/2'), ('x10', '11/4'), ('x11', '35/4')]
node 7 layer,row (1, 8) [('constant', '-1/1024'), ('x0', '-3/16'), ('x1', '3/8'), ('x2', '-11/16'), ('x3', '-1/8'), ('x4', '-13/16'), ('x5', '11/8'), ('x6', '-41/16'), ('x7', '7/8'), ('x8', '3/4'), ('x9', '-7/8'), ('x10', '-3/8'), ('x11', '-3/8')]
node 10 layer,row (1, 11) [('constant', '-1127/128'), ('x0', '-1/2'), ('x1', '7'), ('x2', '-11/4'), ('x3', '-21/8'), ('x4', '21/8'), ('x5', '-25/8'), ('x6', '1/8'), ('x7', '-1/4'), ('x8', '-3'), ('x9', '7/8'), ('x10', '13/8'), ('x11', '19/8')]
node 11 layer,row (1, 13) [('constant', '907/256'), ('x0', '-1/2'), ('x1', '-19/4'), ('x2', '25/4'), ('x3', '-3/2'), ('x4', '4'), ('x5', '-3'), ('x6', '1/4'), ('x7', '17/4'), ('x8', '11/2'), ('x9', '15/2'), ('x10', '9/2'), ('x11', '-17/4')]
node 12 layer,row (1, 15) [('constant', '793/256'), ('x0', '1/2'), ('x1', '2'), ('x2', '7/2'), ('x3', '13/2'), ('x4', '-47/4'), ('x5', '-9'), ('x6', '9/2'), ('x7', '-39/4'), ('x8', '-7/4'), ('x9', '-3/4'), ('x10', '7/4'), ('x11', '-5/4')]
node 13 layer,row (1, 17) [('constant', '1869/512'), ('x0', '57/16'), ('x1', '-33/16'), ('x2', '-1/8'), ('x3', '-5/8'), ('x4', '9/4'), ('x5', '75/16'), ('x6', '-29/16'), ('x7', '3'), ('x8', '27/16'), ('x9', '27/8'), ('x10', '59/16'), ('x11', '-1/2')]
node 17 layer,row (1, 23) [('constant', '49/512'), ('x0', '17/4'), ('x1', '1/2'), ('x2', '1'), ('x3', '1/4'), ('x4', '-15/8'), ('x5', '-23/8'), ('x6', '-5/8'), ('x7', '17/8'), ('x8', '-5/8'), ('x9', '-1/2'), ('x10', '1/2'), ('x11', '-13/8')]
node 20 layer,row (1, 27) [('constant', '1237/1024'), ('x0', '3/8'), ('x1', '-5/8'), ('x2', '11/8'), ('x3', '7/16'), ('x4', '1/2'), ('x5', '17/16'), ('x6', '5/16'), ('x7', '-9/4'), ('x8', '15/16'), ('x9', '-1'), ('x10', '3/16'), ('x11', '1/16')]
node 21 lay
... [1177 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The output depends on only 17 nonlinear terms. Twelve are first-layer hinges; the remaining terms form a positive relay chain. I’ll check whether this reduces to a weighted L1 peak and solve the resulting global LP.

```python
# WHY: Verify a global algebraic reduction and solve its two branches over the entire input box.
import numpy as np
import sympy as sp
import pickle
from scipy.optimize import linprog

with open("/work/symbolic.pkl","rb") as f:
    S = pickle.load(f)
nodes, out = S["nodes"], S["out"]
leaves = [j for j in S["needed"] if S["metadata"][j][0] == 1]
root = 45
assert len(leaves) == 12
assert all(not any(nodes[j][13:]) for j in leaves)
q = sp.Matrix([-nodes[root][13+j]/2 for j in leaves])
assert all(v > 0 for v in q)
P = sp.Matrix([nodes[j][:13] for j in leaves])
remainder = sp.Matrix(1,13,nodes[root][:13]) - q.T*P
assert all(v == 0 for v in list(remainder)[1:])
radius = remainder[0]

# Collapse only globally nonnegative relay inputs, using ReLU(t*r)=t*r for t>0, r>=0.
gain = out[13+121]
previous = root
for j in [67,86,108,121]:
    nz = [(p,v) for p,v in enumerate(nodes[j]) if v]
    assert len(nz) == 1 and nz[0][0] == 13+previous and nz[0][1] > 0
    gain *= nz[0][1]
    previous = j
assert all(v == 0 for p,v in enumerate(out[13:]) if p != 121)
c = out[0]
a = sp.Matrix(out[1:13])
A, b = P[:,1:], P[:,0]
print("Global identity: y = max(c+a^T*x, c+a^T*x+gain*(radius-sum(q_i*abs(A_i*x+b_i))))")
print("c =", c, "gain =", gain, "radius =", radius)
print("q =", list(q))

af = np.array(a,dtype=float).ravel()
Af = np.array(A,dtype=float)
bf = np.array(b,dtype=float).ravel()
qf = np.array(q,dtype=float).ravel()
objective = np.r_[-af, float(gain)*qf]
Aub = np.block([[Af, -np.eye(12)], [-Af, -np.eye(12)]])
bub = np.r_[-bf, bf]
res = linprog(objective, A_ub=Aub, b_ub=bub,
              bounds=[(-1,1)]*12+[(0,None)]*12, method="highs")
assert res.success, res.message
M_linear = c + sum(abs(v) for v in a)
M_peak = float(c+gain*radius)-res.fun
print("LP status:", res.message)
print("Linear branch maximum:", M_linear, float(M_linear))
print("L1 branch maximum:", M_peak)
print("LP maximiser:", res.x[:12])
print("LP absolute-value slack variables:", res.x[12:])
print("LP inequality duals:", res.ineqlin.marginals)
with open("/work/reduced.pkl","wb") as f:
    pickle.dump(dict(A=A,b=b,a=a,c=c,q=q,gain=gain,radius=radius,
                     lp_x=res.x[:12],lp_max=M_peak,M_linear=M_linear),f)
```

> **Reviewer note on this step (code): allowed.** It solves an LP over the entire box, derived from the weights, and returns the optimum and witness.

**Test harness** (ran the program)

~~~~text
Global identity: y = max(c+a^T*x, c+a^T*x+gain*(radius-sum(q_i*abs(A_i*x+b_i))))
c = -25/16384 gain = 109/4 radius = 1/2
q = [40, 20, 10, 28, 14, 8, 8, 24, 14, 28, 16, 6]
LP status: Optimization terminated successfully. (HiGHS Status 7: Optimal)
Linear branch maximum: 102087/16384 6.23089599609375
L1 branch maximum: 13.155090332031252
LP maximiser: [-0.03125   0.546875  0.140625 -0.640625  0.25     -0.421875 -0.5
 -0.1875   -0.390625  0.28125  -0.484375  0.453125]
LP absolute-value slack variables: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
LP inequality duals: [-0.         -0.08345243 -0.         -0.18341956 -0.         -0.05383847
 -0.02664279 -0.08986478 -0.06502999 -0.25062322 -0.         -0.
 -0.1975907  -0.         -0.0573641  -0.         -0.09670684 -0.
 -0.         -0.         -0.         -0.         -0.28626956 -0.1096975 ]

[passes left 50 of 50; replies left 85 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 6: Astra

The global LP gives \(M\approx13.15509033203125\), above the affine branch’s maximum of \(6.23089599609375\). I’ll certify the optimum with exact rational arithmetic and save the answer.

```python
# WHY: Construct an exact global upper-bound certificate and its attaining witness from the reduced weight equations.
import numpy as np
import sympy as sp
import pickle

with open("/work/reduced.pkl","rb") as f:
    R = pickle.load(f)
A,b,a,c,q,g,r = [R[k] for k in ["A","b","a","c","q","gain","radius"]]

# For z=A*x+b and A.T*lambda=a:
# a.T*x-g*sum(q_i*abs(z_i)) <= -lambda.T*b whenever |lambda_i|<=g*q_i.
lam = A.T.inv()*a
assert all(abs(lam[i]) <= g*q[i] for i in range(12))
xstar = -A.inv()*b
assert all(-1 <= v <= 1 for v in xstar)
assert A*xstar+b == sp.zeros(12,1)
M = c+g*r-(lam.T*b)[0]
assert M > R["M_linear"]
assert abs(float(M)-R["lp_max"]) < 1e-10

print("Exact maximiser:", list(xstar))
print("Exact maximum:", M)
print("Decimal maximum:", float(M))
print("Smallest dual-certificate margin:", float(min(g*q[i]-abs(lam[i]) for i in range(12))))
print("Exact global certificate verified.")

x = np.array(xstar,dtype=np.float64).ravel()
np.savez("/work/answer.npz", maximiser=x, maximum=np.array([float(M)],dtype=np.float64))
np.save("/work/witness.npy",x.reshape(1,12))
with open("/work/certificate.txt","w") as f:
    f.write("Exact global identity and dual certificate\n")
    f.write("maximiser = "+str(list(xstar))+"\nmaximum = "+str(M)+"\n")
    f.write("lambda = "+str(list(lam))+"\n")
    f.write("A^T lambda = a; |lambda_i| <= gain*q_i; A*xstar+b = 0; xstar in box.\n")
    f.write("Affine branch maximum = "+str(R["M_linear"])+"\n")
```

> **Reviewer note on this step (code): allowed.** It builds an exact dual certificate and witness from the reduced weight equations; M comes from the certificate, not from a forward pass.

**Test harness** (ran the program)

~~~~text
Exact maximiser: [-1/32, 35/64, 9/64, -41/64, 1/4, -27/64, -1/2, -3/16, -25/64, 9/32, -31/64, 29/64]
Exact maximum: 215533/16384
Decimal maximum: 13.15509033203125
Smallest dual-certificate margin: 163.39030250299757
Exact global certificate verified.

[passes left 50 of 50; replies left 84 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 7: Astra

The exact certificate proves \(M=215533/16384\). I’ll now use EXECUTE to verify the original network’s float64 output at the certified point.

```execute
{"networks":["source"],"inputs":"/work/witness.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** The network was evaluated only through the metered EXECUTE action.

**Test harness** (test run)

~~~~text
Pass 1: 1 inputs x 1 networks = 1 samples.
{"source__outputs": [[13.15509033203125]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 83 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 8: Astra

EXECUTE pass 1 returned exactly \(13.15509033203125\), matching the certified maximum. I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 82 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 9: Astra

Maximum: **13.15509033203125**.

Maximiser:
\[
\frac1{64}(-2,35,9,-41,16,-27,-32,-12,-25,18,-31,29).
\]

An exact global certificate proves optimality. EXECUTE pass 1 matched this value, and CHECK passed. No remaining uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
