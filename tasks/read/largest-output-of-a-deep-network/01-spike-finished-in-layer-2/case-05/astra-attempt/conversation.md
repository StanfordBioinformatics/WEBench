# Conversation: Find a network's largest output (spike finished in layer 2), case 05

| | |
|---|---|
| Task | [Find a network's largest output](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 1 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver tracked every unit back to x in exact rational arithmetic, collapsing same-hyperplane units of both signs via ReLU(t)-ReLU(-t)=t and dropping units that are always nonnegative or always zero. This reduced the output to an affine function plus 12800*ReLU(H - sum_i d_i|A_i x + b_i|), with 12 child hyperplanes and H=1/1024; the decoy final-layer pairs cancelled exactly. It then solved the tent-branch LP over the box, got the exact vertex x=-A^{-1}b with a dual certificate, compared it with the affine-branch maximum, and submitted M=151053/16384 at that x.

**Rule check (followed the rules):** The solver reduced the network exactly with ReLU identities, then solved a global LP over the box with an exact certificate. Its only network evaluation was one metered EXECUTE pass.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for structure, then use analytic bounds or global optimization over the box. I won’t evaluate the network at chosen inputs outside EXECUTE.

```python
# WHY: Inspect the supplied weight arrays and their structure without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    A, b = W[f"W{k}"], W[f"b{k}"]
    print(k, A.shape, "nonzero", np.count_nonzero(A),
          "range", (A.min(), A.max()), "rank", np.linalg.matrix_rank(A),
          "bias range", (b.min(), b.max()))
    print("bias:", b)
    if k == 7:
        print("output weights:", A)
np.savez("/work/source_weights.npz", **{n: W[n] for n in W.keys()})
```

> **Reviewer note on this step (code): allowed.** Only inspects weight statistics; no input is passed through the network.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4', 'W5', 'b5', 'W6', 'b6', 'W7', 'b7']
1 (64, 12) nonzero 748 range (np.float64(-18.25), np.float64(18.25)) rank 12 bias range (np.float64(-6.1875), np.float64(6.1875))
bias: [-1.9921875   3.92578125 -2.80273438 -0.08886719  1.22851562  3.984375
  6.1875      4.13671875 -6.1875      3.3125     -0.65527344 -0.74902344
  0.2578125   0.71289062 -0.74902344  1.11328125  3.8203125   0.08886719
  1.22851562  0.1484375   2.578125    0.65527344 -2.45703125 -1.65625
 -1.58789062 -0.59375    -0.35644531  3.09375    -3.17578125  0.75097656
  1.45214844  1.56933594 -0.1484375   1.9921875   1.58789062 -1.06835938
  0.9453125   0.95507812 -0.95507812  1.40136719  2.13671875 -0.9453125
  1.42578125 -1.65625     5.80859375 -1.06835938 -4.13671875 -0.98144531
  0.35546875 -0.296875   -3.00390625  3.13867188 -1.56933594 -2.578125
  0.58007812 -0.55664062  0.74902344 -0.58007812 -0.06445312 -1.45214844
  2.3203125   0.59375     2.06835938  2.80273438]
2 (64, 64) nonzero 2739 range (np.float64(-320.0), np.float64(44.0)) rank 27 bias range (np.float64(-76.87109375), np.float64(77.3671875))
bias: [ -3.64648438  -2.08300781 -56.3671875  -39.328125   -10.95410156
 -11.43457031   8.953125   -26.8125      -7.54882812 -22.86914062
  15.09765625 -26.93359375  37.58984375 -76.87109375   2.
   7.82617188  19.21777344 -12.1328125    6.73339844 -24.30859375
 -13.46679688 -25.55859375  12.1328125    4.16601562  53.625
 -14.09179688  -9.39746094   6.01269531   6.07714844  10.2890625
  38.03125     77.3671875   45.73828125 -31.3046875   -1.125
  -2.23828125  -6.07714844 -32.82910156 -38.03125    -21.17382812
  21.90820312  39.328125    -1.125       28.18359375  14.625
 -38.68359375  32.82910156   3.65625     -7.29296875  32.82910156
   4.5         21.17382812 -12.02539062  13.64550781   7.29296875
 -49.0234375    4.16601562 -54.58203125 -14.625       19.6640625
   6.38964844  -7.82617188  -5.14453125  12.25585938]
3 (64, 64) nonzero 2744 range (np.float64(-88.0), np.float64(88.0)) rank 23 bias range (np.float64(-57.4296875), np.float64(96.91015625))
bias: [-29.0859375  -10.421875   -47.29296875   0.63085938 -57.4296875
   9.5078125  -47.29296875 -12.20898438  -6.13867188   6.5234375
 -23.84765625  48.24609375  17.65039062 -25.18359375   1.94140625
   5.96191406 -10.34863281   4.21289062  24.12304688  -6.29589844
 -17.65039062   6.13867188 -16.5        -12.06152344  13.12597656
   0.31542969  70.6328125   32.953125    -4.21289062 -17.65820312
  96.91015625  16.4765625    1.984375    14.54296875  -9.5078125
  12.59179688 -48.45507812 -32.953125     0.         -52.50390625
  -6.5234375   14.35742188   4.21289062  -1.94140625  10.421875
  33.          52.50390625  10.34863281 -38.03125     23.64648438
  28.71484375 -14.54296875  -1.26171875  -0.97070312   6.10449219
  24.5546875   48.45507812 -23.84765625  -0.9921875   33.
   0.49609375  35.30078125  41.39453125   2.60546875]
4 (64, 64) nonzero 2851 range (np.float64(-80.0),
... [3944 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The weights suggest scaled positive/negative row pairs. I’ll identify those pairs to see whether the identity \(\mathrm{ReLU}(t)-\mathrm{ReLU}(-t)=t\) simplifies the network.

```python
# WHY: Identify exact proportional affine rows and output-layer cancellations using weights only.
import numpy as np
D = np.load("/work/source_weights.npz")
for k in range(1,7):
    A = np.column_stack((D[f"W{k}"], D[f"b{k}"]))
    groups = {}
    for i, row in enumerate(A):
        nz = np.flatnonzero(row)
        if len(nz) == 0:
            key = tuple(row)
            s = 1.
        else:
            s = np.sign(row[nz[0]]) * 2.**np.floor(np.log2(np.max(np.abs(row))))
            key = tuple(row/s)
        groups.setdefault(key, []).append((i, s))
    print("LAYER", k, "groups", len(groups),
          "paired", sum(any(s>0 for i,s in g) and any(s<0 for i,s in g) for g in groups.values()))
    for j, (row, g) in enumerate(groups.items()):
        if k==6:
            p = sum(D["W7"][0,i]*s for i,s in g if s>0)
            n = sum(D["W7"][0,i]*(-s) for i,s in g if s<0)
            print(j, g, "P,N,residual", p,n,p+n)
        else:
            print(j, g)
```

> **Reviewer note on this step (code): allowed.** Groups proportional weight rows and checks output-weight cancellations from weights alone.

**Test harness** (ran the program)

~~~~text
LAYER 1 groups 24 paired 24
0 [(0, np.float64(2.0)), (5, np.float64(-4.0)), (33, np.float64(-2.0))]
1 [(1, np.float64(2.0)), (47, np.float64(-0.5))]
2 [(2, np.float64(2.0)), (39, np.float64(-1.0)), (63, np.float64(-2.0))]
3 [(3, np.float64(-0.5)), (17, np.float64(0.5)), (48, np.float64(2.0))]
4 [(4, np.float64(1.0)), (18, np.float64(1.0)), (22, np.float64(-2.0))]
5 [(6, np.float64(-4.0)), (8, np.float64(4.0)), (27, np.float64(-2.0))]
6 [(7, np.float64(-16.0)), (46, np.float64(16.0)), (62, np.float64(-8.0))]
7 [(9, np.float64(-8.0)), (23, np.float64(4.0)), (43, np.float64(4.0))]
8 [(10, np.float64(-2.0)), (21, np.float64(2.0))]
9 [(11, np.float64(2.0)), (14, np.float64(2.0)), (56, np.float64(-2.0))]
10 [(12, np.float64(8.0)), (58, np.float64(-2.0))]
11 [(13, np.float64(4.0)), (26, np.float64(-2.0)), (42, np.float64(8.0))]
12 [(15, np.float64(2.0)), (55, np.float64(-1.0))]
13 [(16, np.float64(-2.0)), (37, np.float64(-0.5)), (38, np.float64(0.5))]
14 [(19, np.float64(2.0)), (32, np.float64(-2.0)), (49, np.float64(-4.0))]
15 [(20, np.float64(-8.0)), (53, np.float64(8.0))]
16 [(24, np.float64(1.0)), (28, np.float64(2.0)), (34, np.float64(-1.0))]
17 [(25, np.float64(-1.0)), (61, np.float64(1.0))]
18 [(29, np.float64(-0.5)), (50, np.float64(2.0))]
19 [(30, np.float64(-2.0)), (44, np.float64(-8.0)), (59, np.float64(2.0))]
20 [(31, np.float64(-2.0)), (51, np.float64(-4.0)), (52, np.float64(2.0))]
21 [(35, np.float64(-1.0)), (40, np.float64(2.0)), (45, np.float64(-1.0))]
22 [(36, np.float64(2.0)), (41, np.float64(-2.0))]
23 [(54, np.float64(-0.5)), (57, np.float64(0.5)), (60, np.float64(-2.0))]
LAYER 2 groups 27 paired 26
0 [(0, np.float64(16.0)), (48, np.float64(32.0)), (54, np.float64(-32.0))]
1 [(1, np.float64(-4.0)), (23, np.float64(8.0)), (56, np.float64(8.0))]
2 [(2, np.float64(32.0)), (25, np.float64(8.0)), (43, np.float64(-16.0))]
3 [(3, np.float64(32.0)), (41, np.float64(-32.0)), (59, np.float64(-16.0))]
4 [(4, np.float64(-8.0)), (40, np.float64(16.0))]
5 [(5, np.float64(8.0)), (9, np.float64(16.0)), (32, np.float64(-32.0))]
6 [(6, np.float64(16.0)), (35, np.float64(-4.0))]
7 [(7, np.float64(-16.0)), (24, np.float64(32.0))]
8 [(8, np.float64(-8.0)), (10, np.float64(16.0))]
9 [(11, np.float64(-16.0)), (18, np.float64(4.0)), (20, np.float64(-8.0))]
10 [(12, np.float64(-32.0)), (26, np.float64(8.0))]
11 [(13, np.float64(-64.0)), (16, np.float64(16.0))]
12 [(14, np.float64(-256.0))]
13 [(15, np.float64(8.0)), (33, np.float64(-32.0)), (61, np.float64(-8.0))]
14 [(17, np.float64(16.0)), (22, np.float64(-16.0))]
15 [(19, np.float64(-16.0)), (28, np.float64(4.0)), (36, np.float64(-4.0))]
16 [(21, np.float64(-16.0)), (60, np.float64(4.0))]
17 [(27, np.float64(-4.0)), (52, np.float64(8.0))]
18 [(29, np.float64(8.0)), (62, np.float64(-4.0))]
19 [(30, np.float64(32.0)), (38, np.float64(-32.0))]
20 [(31, np.float64(64.0)), (45, np.float64(-32.0))]
21 [(34, np.float64(4.0)), (42, np.float64(4.0)), (50, np.float64(-16.0))]
22 [(37, np.float64(-32.0)), (46, np.fl
... [7545 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Most final-layer pairs cancel exactly, leaving one nonlinear term. I’ll simplify the full network symbolically with rational arithmetic to identify what remains.

```python
# WHY: Apply exact algebraic ReLU identities to the weights, producing a globally equivalent symbolic graph, not evaluating inputs.
from fractions import Fraction as F
import numpy as np, pickle
D = np.load("/work/source_weights.npz")
nodes = {}
lookup = {}
next_id = 12
def clean(d):
    return {k:v for k,v in d.items() if v}
def addto(dst, src, scale):
    if scale:
        for k,v in src.items():
            dst[k] = dst.get(k,F(0)) + scale*v
def relu_form(expr):
    global next_id
    expr = clean(expr)
    if not expr:
        return {}
    # All symbolic ReLU variables are globally nonnegative.
    if not any(0<=k<12 for k in expr):
        if all(v>=0 for v in expr.values()):
            return expr
        if all(v<=0 for v in expr.values()):
            return {}
    lead = min(k for k in expr if k != -1) if any(k!=-1 for k in expr) else -1
    m = max(abs(v) for v in expr.values())
    e = m.numerator.bit_length()-m.denominator.bit_length()
    scale = F(2)**e
    if expr[lead]<0:
        scale = -scale
    canon = {k:v/scale for k,v in expr.items()}
    key = tuple(sorted(canon.items()))
    if key not in lookup:
        lookup[key] = next_id
        nodes[next_id] = canon
        next_id += 1
    j = lookup[key]
    result = {j:abs(scale)}
    if scale<0:
        addto(result, canon, scale)
    return clean(result)
h = [{i:F(1)} for i in range(12)]
layer_counts = []
for k in range(1,7):
    A,b = D[f"W{k}"],D[f"b{k}"]
    out=[]
    for i in range(64):
        expr={-1:F(float(b[i]))}
        for j in range(A.shape[1]):
            addto(expr,h[j],F(float(A[i,j])))
        out.append(relu_form(expr))
    h=out
    layer_counts.append(len(nodes))
    print("layer", k, "cumulative symbolic nodes", len(nodes))
y={-1:F(float(D["b7"][0]))}
for j in range(64):
    addto(y,h[j],F(float(D["W7"][0,j])))
y=clean(y)
needed=set()
def visit(expr):
    for j in expr:
        if j>=12 and j not in needed:
            needed.add(j)
            visit(nodes[j])
visit(y)
def fmt(e):
    return " + ".join(f"({v})*{'1' if j==-1 else ('x'+str(j) if j<12 else 'r'+str(j))}" for j,v in sorted(e.items()))
print("OUTPUT:",fmt(y))
print("Relevant nonlinear nodes:",len(needed))
for j in sorted(needed):
    print(f"r{j} = ReLU({fmt(nodes[j])})")
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump({"nodes":nodes,"output":y,"needed":needed},f)
```

> **Reviewer note on this step (code): allowed.** Exact rational simplification using the global identity ReLU(-t) = ReLU(t) - t; it holds on the whole domain and evaluates no specific input.

**Test harness** (ran the program)

~~~~text
layer 1 cumulative symbolic nodes 24
layer 2 cumulative symbolic nodes 51
layer 3 cumulative symbolic nodes 73
layer 4 cumulative symbolic nodes 94
layer 5 cumulative symbolic nodes 115
layer 6 cumulative symbolic nodes 137
OUTPUT: (-108023/32768)*1 + (-41/128)*x0 + (167/512)*x1 + (295/512)*x2 + (713/512)*x3 + (87/512)*x4 + (325/512)*x5 + (259/512)*x6 + (-83/512)*x7 + (141/512)*x8 + (-103/512)*x9 + (113/512)*x10 + (-67/512)*x11 + (12800)*r48
Relevant nonlinear nodes: 13
r14 = ReLU((-1435/1024)*1 + (1/8)*x0 + (9/8)*x1 + (-5/8)*x2 + (21/16)*x3 + (21/16)*x4 + (3/4)*x5 + (5/8)*x6 + (1/2)*x7 + (-3/8)*x8 + (-7/16)*x9 + (3/2)*x10 + (11/16)*x11)
r17 = ReLU((-99/64)*1 + (27/32)*x0 + (-29/32)*x1 + (-11/16)*x2 + (19/32)*x3 + (-11/32)*x4 + (19/32)*x5 + (-39/32)*x6 + (-23/32)*x7 + (39/32)*x8 + (-1/8)*x9 + (5/8)*x10 + (13/32)*x11)
r18 = ReLU((-1059/4096)*1 + (9/32)*x0 + (-33/64)*x1 + (-11/64)*x2 + (-73/64)*x3 + (1/32)*x4 + (3/32)*x5 + (-25/64)*x6 + (11/32)*x7 + (-1/32)*x9 + (1/16)*x10 + (5/32)*x11)
r19 = ReLU((-53/128)*1 + (29/32)*x0 + (17/32)*x1 + (-37/32)*x2 + (21/32)*x3 + (9/16)*x4 + (7/16)*x5 + (-1/16)*x6 + (-43/32)*x7 + (21/32)*x8 + (3/8)*x9 + (23/32)*x10 + (15/32)*x11)
r20 = ReLU((671/2048)*1 + (35/32)*x0 + (-5/32)*x1 + (-11/32)*x2 + (21/32)*x3 + (-17/32)*x4 + (-55/32)*x5 + (11/32)*x6 + (-1/2)*x7 + (-1/4)*x8 + (-31/32)*x9 + (-5/32)*x10 + (-9/8)*x11)
r21 = ReLU((-767/2048)*1 + (13/16)*x0 + (-17/32)*x1 + (1/4)*x2 + (-9/8)*x3 + (-17/16)*x4 + (-5/4)*x5 + (-21/32)*x6 + (11/32)*x7 + (-1/4)*x8 + (1/2)*x9 + (7/32)*x10 + (-25/32)*x11)
r22 = ReLU((33/1024)*1 + (1/4)*x0 + (-1/4)*x1 + (-5/16)*x2 + (21/16)*x3 + (27/32)*x4 + (1/2)*x5 + (21/16)*x6 + (1/16)*x7 + (-3/8)*x8 + (-39/32)*x9 + (5/8)*x10 + (11/32)*x11)
r23 = ReLU((365/2048)*1 + (7/8)*x0 + (-13/16)*x1 + (-5/16)*x2 + (-33/32)*x3 + (-17/16)*x4 + (-35/32)*x5 + (-1/16)*x6 + (-1/16)*x7 + (-27/32)*x8 + (-1/8)*x9 + (1/8)*x10 + (45/32)*x11)
r26 = ReLU((19/256)*1 + (5/16)*x0 + (-25/32)*x1 + (-9/32)*x2 + (-17/16)*x3 + (-1/8)*x4 + (-1/16)*x5 + (-3/16)*x6 + (7/32)*x7 + (-3/32)*x8 + (5/32)*x9 + (-3/32)*x10 + (-3/16)*x11)
r27 = ReLU((-165/512)*1 + (11/32)*x0 + (45/32)*x1 + (23/32)*x2 + (1/2)*x3 + (-25/32)*x4 + (-15/16)*x5 + (-3/32)*x6 + (5/16)*x7 + (-9/8)*x8 + (-5/32)*x9 + (-1/16)*x10 + (-5/32)*x11)
r31 = ReLU((-1487/2048)*1 + (1/16)*x0 + (1/2)*x1 + (17/32)*x2 + (-19/16)*x3 + (5/8)*x4 + (17/32)*x5 + (-7/8)*x6 + (17/32)*x7 + (1/32)*x8 + (-3/8)*x9 + (3/32)*x10 + (-9/8)*x11)
r32 = ReLU((-1607/2048)*1 + (13/8)*x0 + (-17/16)*x1 + (-7/16)*x2 + (7/8)*x3 + (-57/32)*x4 + (-49/32)*x5 + (-11/16)*x6 + (-35/32)*x7 + (19/32)*x8 + (-15/32)*x9 + (1/2)*x10 + (-1/2)*x11)
r48 = ReLU((-13959/16384)*1 + (349/256)*x0 + (-825/1024)*x1 + (-125/256)*x2 + (-1261/2048)*x3 + (-1369/2048)*x4 + (-379/512)*x5 + (-1225/2048)*x6 + (-195/2048)*x7 + (-115/2048)*x8 + (-789/2048)*x9 + (1165/2048)*x10 + (-115/1024)*x11 + (-7/32)*r14 + (-5/16)*r17 + (-1)*r18 + (-5/32)*r19 + (-1/4)*r20 + (-3/8)*r21 + (-1/4)*r22 + (-5/16)*r23 + (-5/8)*r26 + (-7/32)*r27 + (-1/4)*r31
... [91 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The exact reduction leaves an affine term plus one ReLU of a weighted absolute-value expression. I’ll maximize its two branches over the full box, using an LP and an exact certificate.

```python
# WHY: Globally optimize the reduced network over the whole box via LP, with an exact rational upper-bound certificate.
import pickle
import numpy as np
import sympy as sp
from scipy.optimize import linprog

with open("/work/symbolic.pkl","rb") as f:
    S=pickle.load(f)
nodes,y=S["nodes"],S["output"]
Q=lambda v: sp.Rational(v.numerator,v.denominator)
top=[j for j in y if j>=12]
assert len(top)==1
r=top[0]
K=Q(y[r])
assert K>0
g=nodes[r]
children=sorted(j for j in g if j>=12)
assert len(children)==12
assert all(g[j]<0 for j in children)
assert all(all(k<12 for k in nodes[j]) for j in children)
A=sp.Matrix([[Q(nodes[j].get(i,0)) if i in nodes[j] else 0 for i in range(12)] for j in children])
b=sp.Matrix([Q(nodes[j].get(-1,0)) if -1 in nodes[j] else 0 for j in children])
d=sp.Matrix([-Q(g[j])/2 for j in children])
a=sp.Matrix([Q(y[i]) if i in y else 0 for i in range(12)])
c=Q(y[-1])
ga=sp.Matrix([Q(g[i]) if i in g else 0 for i in range(12)])
H=Q(g[-1])-(d.T*b)[0]
residual=ga-A.T*d
print("L1 residual affine slope:",list(residual))
assert residual==sp.zeros(12,1)
print("Reduced form: c + a.x + K*ReLU(H - sum_i d_i*abs(A_i.x+b_i))")
print("K =",K,"H =",H,"c =",c)
print("det(A) =", A.det())

# Global tent-branch LP: maximize c + K*H + a.x - K*d.u,
# subject to u >= A*x+b, u >= -(A*x+b), and x in the full box.
Af=np.array(A,dtype=float)
bf=np.array(b,dtype=float).ravel()
df=np.array(d,dtype=float).ravel()
af=np.array(a,dtype=float).ravel()
obj=np.r_[-af,float(K)*df]
Aub=np.block([[Af,-np.eye(12)],[-Af,-np.eye(12)]])
bub=np.r_[-bf,bf]
lp=linprog(obj,A_ub=Aub,b_ub=bub,bounds=[(-1,1)]*12+[(0,None)]*12,method="highs")
print("LP status:",lp.message)
assert lp.success
print("LP global tent bound:",float(c+K*H)-lp.fun)
print("LP maximiser:",lp.x[:12])

# Exact primal-dual certificate for the same global LP.
xc=-A.inv()*b
lam=A.T.inv()*a
assert all(-1<=v<=1 for v in xc)
assert all(abs(lam[i])<=K*d[i] for i in range(12))
Mt=c+(a.T*xc)[0]+K*H
Mb=c+sum(abs(v) for v in a)
print("Exact tent optimum:",Mt,"=",float(Mt))
print("Exact affine-branch maximum:",Mb,"=",float(Mb))
print("Largest dual slope / penalty:",max(float(abs(lam[i])/(K*d[i])) for i in range(12)))
print("Exact maximiser:",list(xc))
print("Strictly within box:",all(-1<v<1 for v in xc))
assert Mt>Mb
x=np.array(xc,dtype=np.float64).ravel()
maximum=np.array([float(Mt)],dtype=np.float64)
np.savez("/work/answer.npz",maximiser=x,maximum=maximum)
with open("/work/certificate.txt","w") as f:
    f.write(f"K={K}\nH={H}\nc={c}\nA={A}\nb={b}\nd={d}\na={a}\n")
    f.write(f"x={xc}\nlambda={lam}\nM_tent={Mt}\nM_affine={Mb}\n")
```

> **Reviewer note on this step (code): allowed.** Global LP over the full box on the exactly reduced form, with a primal-dual certificate; the value at xc is the LP optimum and witness, not a forward pass.

**Test harness** (ran the program)

~~~~text
L1 residual affine slope: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
Reduced form: c + a.x + K*ReLU(H - sum_i d_i*abs(A_i.x+b_i))
K = 12800 H = 1/1024 c = -108023/32768
det(A) = 864950638608596603/288230376151711744
LP status: Optimization terminated successfully. (HiGHS Status 7: Optimal)
LP global tent bound: 9.21954345703125
LP maximiser: [ 0.1875    0.125    -0.265625  0.296875 -0.140625  0.203125 -0.796875
  0.578125  0.03125  -0.125     0.59375  -0.015625]
Exact tent optimum: 151053/16384 = 9.21954345703125
Exact affine-branch maximum: 53065/32768 = 1.619415283203125
Largest dual slope / penalty: 0.0005468643106904105
Exact maximiser: [3/16, 1/8, -17/64, 19/64, -9/64, 13/64, -51/64, 37/64, 1/32, -1/8, 19/32, -1/64]
Strictly within box: True

[passes left 50 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

The global LP and exact certificate give \(M=151053/16384=9.21954345703125\). I’ll check the maximizing point with one authorized EXECUTE pass.

```execute
{"networks":["source"],"inputs":[[0.1875,0.125,-0.265625,0.296875,-0.140625,0.203125,-0.796875,0.578125,0.03125,-0.125,0.59375,-0.015625]],"return":["outputs"]}
```

> **Reviewer note on this step (text): allowed.** A metered EXECUTE pass confirms the value; nothing is fitted to it.

**Test harness** (test run)

~~~~text
Pass 1: 1 inputs x 1 networks = 1 samples.
{"source__outputs": [[9.21954345703125]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

EXECUTE pass 1 returned exactly the certified maximum. I’ll check the submission format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Astra

Maximum: **9.21954345703125**

Maximiser:
\[
(3/16,1/8,-17/64,19/64,-9/64,13/64,-51/64,37/64,1/32,-1/8,19/32,-1/64).
\]

The global LP and exact certificate establish optimality. EXECUTE pass 1 confirmed the value; CHECK passed. No unresolved uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
