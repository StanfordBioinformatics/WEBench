# Conversation: Find a network's largest output (spike finished in layer 6), case 02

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

**What Astra did:** The solver propagated every unit back to the input symbolically in exact rational arithmetic, merging proportional rows and rewriting relu(-z)=relu(z)-z, which cancels paired units into affine terms and left 104 live ReLUs. It then tightened per-node pre-activation bounds over the whole box with sequential triangle-LP relaxations and solved an exact big-M MILP (HiGHS) of the reduced network, which proved the optimum 7.981231689453125 with zero gap. It confirmed the MILP witness with one EXECUTE pass and submitted that point and value.

**Rule check (followed the rules):** The solver used symbolic simplification, full-box LP bounds and a MILP, then confirmed the result with one EXECUTE pass. No forward pass outside EXECUTE and no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and use full-domain bounds or optimization, without evaluating the network outside EXECUTE.

```python
# WHY: Inspect weight structure and solver availability; no input is evaluated.
import numpy as np
import scipy
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in range(1, 8):
    A = W[f"W{k}"]
    b = W[f"b{k}"]
    print(f"Layer {k}: shape={A.shape}, nnz={np.count_nonzero(A)}, "
          f"range=[{A.min()}, {A.max()}], bias range=[{b.min()}, {b.max()}]")
    print(" row nnz:", np.count_nonzero(A, axis=1))
    print(" bias:", b)
print("scipy", scipy.__version__)
from scipy.optimize import milp
print("scipy MILP available")
np.savez("/work/source_weights.npz", **W)
```

> **Reviewer note on this step (code): allowed.** Only inspects weight shapes, sparsity and ranges; no input is evaluated.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4', 'W5', 'b5', 'W6', 'b6', 'W7', 'b7']
Layer 1: shape=(64, 12), nnz=721, range=[-14.0, 12.5], bias range=[-82.71484375, 71.5]
 row nnz: [11  9 10 10 12 11 12 12 12 11 11 12 12 12 12 12 12 12 12 11 11 12 11 10
 11 12 12 12 12 12 12 12 11 11 11 12 10 11 12 12 12 12 11 11 12 10 10 11
 12 12 10 12 11 12 12 11 11  9 11 10 10  9 11 12]
 bias: [ 1.74843750e+01 -1.00781250e+00 -8.30078125e-01  9.27734375e-01
  4.13574219e+01 -6.08203125e+00  5.16601562e-01 -4.76953125e+00
  1.70996094e+00 -1.52050781e+00  1.75000000e+00 -2.37851562e+01
 -1.08007812e+00 -1.94628906e+00  2.16015625e+00  2.38476562e+00
 -8.57421875e+00  1.01562500e-01 -8.57421875e+00 -4.60937500e+00
  4.00976562e+00  3.89257812e+00 -1.75000000e+00  1.66015625e+00
 -5.14062500e+00  8.57421875e+00 -1.00390625e+00  5.16601562e-01
 -1.45703125e+00 -5.07812500e-02  7.15000000e+01 -2.06640625e+00
 -8.74218750e+00 -2.30468750e+00  6.08203125e+00 -3.89257812e+00
  1.14062500e+00  1.28515625e+00  4.01562500e+00  1.45703125e+00
 -6.83984375e+00  1.18925781e+01 -3.65234375e-01  2.00488281e+00
 -3.57500000e+01 -1.14062500e+00 -1.85546875e+00 -4.37109375e+00
 -1.08007812e+00 -1.70996094e+00  3.71093750e+00 -8.27148438e+01
 -4.00976562e+00 -5.94628906e+00 -5.07812500e-02 -7.30468750e-01
  7.30468750e-01  1.00781250e+00  4.60937500e+00  1.14062500e+00
 -4.15039062e-01 -5.03906250e-01 -5.14062500e+00 -4.01562500e+00]
Layer 2: shape=(64, 64), nnz=2449, range=[-64.0, 56.0], bias range=[-150.072265625, 155.3046875]
 row nnz: [36 37 49 37 16 52 40 53 52 37 37 48  9 51 10 37 53 45 46 12 28 51 40 36
 45 55 10 46 46 37 46 49  9 12 53 47 37 47 45 36 47 48 53 51 47 47 11 45
 13 36 10 51 16 20 50 52 51 55 11 37 28 50 37 51]
 bias: [  10.96191406  -16.91796875 -101.390625    -40.11621094    4.
  -32.23046875  -45.65234375  -84.84765625   -8.05761719   57.453125
  -28.89257812 -150.07226562    1.          -96.9609375     0.25
   40.11621094   42.42382812   48.66992188   23.66699219    1.
   -9.98242188  -77.65234375   22.82617188   -2.78320312    7.0703125
    9.57910156    0.5         -94.66796875   77.91015625  -28.7265625
  -77.91015625  101.390625      1.            0.25         56.5
  -52.08398438  -33.8359375    52.08398438  -28.28125      11.1328125
  104.16796875   75.03613281  -14.125        -1.99707031  -35.88085938
   17.94042969    0.5         -24.33496094    1.          -21.92382812
    1.          155.3046875     4.            1.           91.609375
   32.23046875    7.98828125   -9.57910156    1.           67.671875
   19.96484375  -91.609375     57.78515625   24.24023438]
Layer 3: shape=(64, 64), nnz=1861, range=[-48.0, 60.0], bias range=[-38.68359375, 49.47265625]
 row nnz: [31 38 32 37  7 40 33  9 22 45 38 32 41 22 32 41  6 40 40 31 40 10 33 40
 31 37  9 11 42 40 41 40 36 40 11 42 31 36  8  5 45 31 40 33 34 31 31 24
  7 22 40 24  9 38 38  5  8 32 33 32 34 32  7 31]
 bias: [-3.60156250e+00  4.98828125e+00  9.67089844e+00 -3.700
... [4942 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The weights contain many scaled and sign-reversed rows. I’ll check these algebraic relationships for cancellations that could simplify the exact optimization.

```python
# WHY: Identify proportional affine rows and their output coefficients using weights only.
import numpy as np
D = np.load("/work/source_weights.npz")
for k in range(1,7):
    A = np.column_stack((D[f"W{k}"], D[f"b{k}"]))
    groups = {}
    for i, row in enumerate(A):
        nz = np.flatnonzero(row)
        if not len(nz):
            key = tuple(row); scale = 0.
        else:
            scale = row[nz[0]]
            key = tuple(row / scale)
        groups.setdefault(key, []).append((i, scale))
    print("Layer", k, "proportional groups:", len(groups),
          "sizes:", sorted([len(v) for v in groups.values()]))
    if k in (1, 6):
        for v in groups.values():
            print(v, ("output coefficients: " + str(D["W7"][0, [i for i,s in v]])) if k==6 else "")
```

> **Reviewer note on this step (code): allowed.** Groups proportional weight rows using the weights alone.

**Test harness** (ran the program)

~~~~text
Layer 1 proportional groups: 23 sizes: [2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
[(0, np.float64(2.75)), (32, np.float64(-1.375)), (47, np.float64(-0.6875))] 
[(1, np.float64(-0.25)), (57, np.float64(0.25)), (61, np.float64(-0.125))] 
[(2, np.float64(0.125)), (23, np.float64(-0.25)), (60, np.float64(0.0625))] 
[(3, np.float64(0.375)), (46, np.float64(-0.75)), (50, np.float64(1.5))] 
[(4, np.float64(4.25)), (51, np.float64(-8.5))] 
[(5, np.float64(3.75)), (9, np.float64(0.9375)), (34, np.float64(-3.75))] 
[(6, np.float64(0.5625)), (27, np.float64(0.5625)), (31, np.float64(-2.25))] 
[(7, np.float64(2.75)), (15, np.float64(-1.375))] 
[(8, np.float64(-0.0625)), (40, np.float64(0.25)), (49, np.float64(0.0625))] 
[(10, np.float64(1.375)), (22, np.float64(-1.375))] 
[(11, np.float64(6.75)), (41, np.float64(-3.375)), (53, np.float64(1.6875))] 
[(12, np.float64(0.4375)), (14, np.float64(-0.875)), (48, np.float64(0.4375))] 
[(13, np.float64(0.5625)), (21, np.float64(-1.125)), (35, np.float64(1.125))] 
[(16, np.float64(1.375)), (18, np.float64(1.375)), (25, np.float64(-1.375))] 
[(17, np.float64(1.0)), (29, np.float64(-0.5)), (54, np.float64(-0.5))] 
[(19, np.float64(-0.5)), (33, np.float64(-0.25)), (58, np.float64(0.5))] 
[(20, np.float64(-2.625)), (43, np.float64(-1.3125)), (52, np.float64(2.625))] 
[(24, np.float64(2.75)), (37, np.float64(-0.6875)), (62, np.float64(2.75))] 
[(26, np.float64(0.0625)), (38, np.float64(-0.25)), (63, np.float64(0.25))] 
[(28, np.float64(-3.0625)), (39, np.float64(3.0625))] 
[(30, np.float64(0.75)), (44, np.float64(-0.375))] 
[(36, np.float64(0.5)), (45, np.float64(-0.5)), (59, np.float64(0.5))] 
[(42, np.float64(-0.4375)), (55, np.float64(-0.875)), (56, np.float64(0.875))] 
Layer 2 proportional groups: 37 sizes: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3]
Layer 3 proportional groups: 35 sizes: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3]
Layer 4 proportional groups: 37 sizes: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3]
Layer 5 proportional groups: 36 sizes: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3]
Layer 6 proportional groups: 33 sizes: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
[(0, np.float64(-5.0))] output coefficients: [16.5]
[(1, np.float64(-3.0))] output coefficients: [14.125]
[(2, np.float64(4.5)), (4, np.float64(-4.5)), (62, np.float64(-18.0))] output coefficients: [-0.125      0.03125    0.0234375]
[(3, np.float64(-4.0)), (26, np.float64(1.0)), (42, np.float64(4.0))] output coefficients: [-0.0625   0.125    0.03125]
[(5, np.float64(-1.0)), (13, np.float64(-0.5)), (47, np.float64(0.5))] output coefficients: [ 0.01953125  0.1171875  -0.15625   ]
[(6, np.float64(-7.0)), (10, n
... [2448 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll simplify the network exactly using \(\operatorname{ReLU}(-z)=\operatorname{ReLU}(z)-z\), then identify the nonlinear terms that affect the output.

```python
# WHY: Exact rational symbolic simplification and whole-box interval bounds, not point evaluation.
import numpy as np
from fractions import Fraction as F
import pickle

D = np.load("/work/source_weights.npz")
def addto(dst, src, scale):
    if not scale: return
    for j,v in src.items():
        t = dst.get(j,F(0)) + scale*v
        if t: dst[j]=t
        elif j in dst: del dst[j]
def power2_floor(q):
    q=abs(q)
    e=q.numerator.bit_length()-q.denominator.bit_length()
    p=F(2)**e
    if p>q: p/=2
    return p
bounds={0:(F(1),F(1))}
for j in range(1,13): bounds[j]=(F(-1),F(1))
nodes={}
cache={}
nextid=13
def affine_bounds(e):
    lo=hi=F(0)
    for j,v in e.items():
        l,u=bounds[j]
        lo+=v*(l if v>0 else u)
        hi+=v*(u if v>0 else l)
    return lo,hi
def relu_expr(e, layer, row):
    global nextid
    l,u=affine_bounds(e)
    if l>=0: return e.copy()
    if u<=0: return {}
    first=min(j for j in e if j!=0) if any(j!=0 for j in e) else 0
    s=power2_floor(max(abs(v) for v in e.values()))
    if e[first]<0: s=-s
    ce={j:v/s for j,v in e.items()}
    key=tuple(sorted(ce.items()))
    if key not in cache:
        nid=nextid; nextid+=1
        cache[key]=nid
        cl,cu=affine_bounds(ce)
        nodes[nid]={"expr":ce,"layer":layer,"row":row,"lo":cl,"hi":cu}
        bounds[nid]=(max(F(0),cl),max(F(0),cu))
    nid=cache[key]
    if s>0: return {nid:s}
    ans={nid:-s}
    addto(ans,ce,s)
    return ans
h=[{j:F(1)} for j in range(1,13)]
for k in range(1,7):
    hn=[]
    for i in range(64):
        e={0:F(float(D[f"b{k}"][i]))} if D[f"b{k}"][i] else {}
        for j,v in enumerate(D[f"W{k}"][i]):
            if v: addto(e,h[j],F(float(v)))
        hn.append(relu_expr(e,k,i))
    h=hn
    print("layer",k,"cumulative symbolic ReLUs",len(nodes),
          "current distinct nonlinear variables",len(set(j for e in h for j in e if j>=13)))
out={0:F(float(D["b7"][0]))}
for j,v in enumerate(D["W7"][0]):
    if v: addto(out,h[j],F(float(v)))
live=set()
def visit(j):
    if j<13 or j in live: return
    live.add(j)
    for t in nodes[j]["expr"]: visit(t)
for j in out: visit(j)
print("Output expression:",out)
print("Live ReLUs:",len(live))
for k in range(1,7):
    print("layer",k,"live",sum(nodes[j]["layer"]==k for j in live))
for j in sorted(live):
    n=nodes[j]
    print(j,"L",n["layer"],"expr",n["expr"],"bounds",float(n["lo"]),float(n["hi"]))
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump({"nodes":nodes,"bounds":bounds,"out":out,"live":live},f)
```

> **Reviewer note on this step (code): allowed.** Exact symbolic simplification with interval bounds over the whole box [-1,1]^12; no concrete input is evaluated.

**Test harness** (ran the program)

~~~~text
layer 1 cumulative symbolic ReLUs 21 current distinct nonlinear variables 21
layer 2 cumulative symbolic ReLUs 54 current distinct nonlinear variables 33
layer 3 cumulative symbolic ReLUs 87 current distinct nonlinear variables 41
layer 4 cumulative symbolic ReLUs 120 current distinct nonlinear variables 52
layer 5 cumulative symbolic ReLUs 153 current distinct nonlinear variables 67
layer 6 cumulative symbolic ReLUs 185 current distinct nonlinear variables 79
Output expression: {0: Fraction(-37650075, 16384), 166: Fraction(4224, 1), 167: Fraction(7232, 1), 1: Fraction(-8943, 128), 2: Fraction(-153061, 512), 4: Fraction(140367, 256), 10: Fraction(-37315, 256), 7: Fraction(14225, 64), 5: Fraction(2565, 256), 12: Fraction(67855, 512), 11: Fraction(-27233, 512), 3: Fraction(171773, 512), 173: Fraction(7232, 1), 6: Fraction(-45287, 256), 177: Fraction(3712, 1), 9: Fraction(22701, 512), 179: Fraction(5504, 1), 181: Fraction(6976, 1), 182: Fraction(6400, 1), 8: Fraction(-43283, 256), 185: Fraction(1280, 1), 186: Fraction(4992, 1), 189: Fraction(3264, 1), 190: Fraction(8192, 1), 133: Fraction(8896, 1), 137: Fraction(2784, 1), 139: Fraction(320, 1), 141: Fraction(3648, 1), 114: Fraction(-285, 1), 128: Fraction(3648, 1), 146: Fraction(5504, 1), 148: Fraction(5632, 1), 150: Fraction(1728, 1), 155: Fraction(1920, 1), 158: Fraction(5120, 1), 160: Fraction(4096, 1), 101: Fraction(4448, 1), 105: Fraction(528, 1), 107: Fraction(1568, 1), 111: Fraction(3776, 1), 112: Fraction(8960, 1), 71: Fraction(5632, 1), 74: Fraction(4896, 1), 79: Fraction(1304, 1), 44: Fraction(656, 1), 53: Fraction(2784, 1), 55: Fraction(1024, 1), 61: Fraction(1504, 1), 62: Fraction(3712, 1), 63: Fraction(2944, 1), 64: Fraction(1008, 1), 66: Fraction(1856, 1), 89: Fraction(5280, 1), 95: Fraction(2656, 1), 97: Fraction(5120, 1), 98: Fraction(496, 1), 99: Fraction(2304, 1), 123: Fraction(2080, 1), 125: Fraction(800, 1), 129: Fraction(7360, 1), 130: Fraction(10048, 1), 132: Fraction(7232, 1), 126: Fraction(5248, 1), 83: Fraction(416, 1), 88: Fraction(928, 1), 94: Fraction(1328, 1), 127: Fraction(816, 1), 131: Fraction(11072, 1), 164: Fraction(1664, 1), 165: Fraction(12032, 1), 151: Fraction(6400, 1), 193: Fraction(8512, 1), 194: Fraction(6464, 1), 195: Fraction(6400, 1), 196: Fraction(3328, 1), 197: Fraction(8896, 1)}
Live ReLUs: 104
layer 1 live 6
layer 2 live 20
layer 3 live 20
layer 4 live 21
layer 5 live 21
layer 6 live 16
13 L 1 expr {0: Fraction(1119, 1024), 1: Fraction(11, 64), 2: Fraction(25, 64), 3: Fraction(3, 8), 4: Fraction(25, 32), 5: Fraction(-9, 64), 7: Fraction(-13, 64), 8: Fraction(7, 32), 9: Fraction(47, 64), 10: Fraction(-21, 32), 11: Fraction(-19, 64), 12: Fraction(-1, 4)} bounds -3.1259765625 5.3115234375
19 L 1 expr {0: Fraction(-1221, 2048), 1: Fraction(11, 32), 2: Fraction(5, 8), 3: Fraction(3, 16), 4: Fraction(-75, 64), 5: Fraction(5, 16), 6: Fraction(-3, 64), 7: Fraction(-1, 4), 8: Fraction(-17, 64), 9: Fraction(-57, 64), 10: Fraction(3, 16), 11: Fraction(5, 8), 12: 
... [17109 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Exact symbolic cancellation leaves 104 relevant ReLUs. I’ll tighten their bounds with LP relaxations over the entire input box, then use those bounds in a MILP.

```python
# WHY: Compute certified-form full-domain LP relaxations to tighten MILP big-M bounds.
import numpy as np, pickle, time
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
S=pickle.load(open("/work/symbolic.pkl","rb"))
ids=list(range(1,13))+sorted(S["live"])
idx={j:i for i,j in enumerate(ids)}
n=len(ids)
rows=[]; rhs=[]
vb=[(-1.,1.) for _ in range(12)]+[(0.,float(S["bounds"][j][1])) for j in ids[12:]]
tight={}
t0=time.time()
for count,j in enumerate(ids[12:]):
    e=S["nodes"][j]["expr"]
    c=np.zeros(n)
    for t,v in e.items():
        if t: c[idx[t]]=float(v)
    b=float(e.get(0,0))
    A=csr_matrix(np.array(rows)) if rows else None
    bb=np.array(rhs) if rows else None
    opts={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9}
    rlo=linprog(c,A_ub=A,b_ub=bb,bounds=vb,method="highs",options=opts)
    rhi=linprog(-c,A_ub=A,b_ub=bb,bounds=vb,method="highs",options=opts)
    assert rlo.success and rhi.success, (j,rlo.message,rhi.message)
    margin=2e-8*(1+max(abs(rlo.fun+b),abs(-rhi.fun+b)))
    lo=max(float(S["nodes"][j]["lo"]),rlo.fun+b-margin)
    hi=min(float(S["nodes"][j]["hi"]),-rhi.fun+b+margin)
    tight[j]=(lo,hi)
    vb[idx[j]]=(max(0.,lo),max(0.,hi))
    r=c.copy(); r[idx[j]]-=1
    rows.append(r);rhs.append(-b) # preactivation <= r
    if hi<=0:
        vb[idx[j]]=(0.,0.)
    elif lo>=0:
        rows.append(-r);rhs.append(b) # r <= preactivation
    else:
        alpha=hi/(hi-lo)
        r=-alpha*c; r[idx[j]]+=1
        rows.append(r);rhs.append(alpha*(b-lo))
    if count%20==0:
        print("bounded",count+1,"nodes; elapsed",round(time.time()-t0,2))
c=np.zeros(n)
for t,v in S["out"].items():
    if t: c[idx[t]]=float(v)
const=float(S["out"].get(0,0))
res=linprog(-c,A_ub=csr_matrix(np.array(rows)),b_ub=np.array(rhs),
            bounds=vb,method="highs",options=opts)
print("Whole-box LP output upper bound:",-res.fun+const)
print("Bounds range",min(l for l,u in tight.values()),max(u for l,u in tight.values()))
print("Unstable",sum(l<0<u for l,u in tight.values()),"of",len(tight))
print("Final-layer preactivation bounds:")
for j in ids[12:]:
    if S["nodes"][j]["layer"]==6:
        print(j,tight[j])
pickle.dump({"ids":ids,"idx":idx,"tight":tight,"vb":vb,"c":c,"const":const},
            open("/work/lp_bounds.pkl","wb"))
```

> **Reviewer note on this step (code): allowed.** LP relaxation bounds are computed over the full input box.

**Test harness** (ran the program)

~~~~text
bounded 1 nodes; elapsed 0.04
bounded 21 nodes; elapsed 0.3
bounded 41 nodes; elapsed 0.57
bounded 61 nodes; elapsed 0.86
bounded 81 nodes; elapsed 1.17
bounded 101 nodes; elapsed 1.5
Whole-box LP output upper bound: 251.87006573393592
Bounds range -13.277873269139398 10.32177734375
Unstable 71 of 104
Final-layer preactivation bounds:
166 (-4.4454666414190385, 0.0019537358555764958)
167 (-2.4569814849421663, 0.001953386328369904)
173 (-0.48333116314216606, 0.00188447047056772)
177 (-0.7200622902606201, -0.08647102126969904)
179 (-0.509460479407959, 0.0019176585593097446)
181 (-0.8491941155442168, 0.0019536265675650258)
182 (-2.1168157669966314, 0.0018845031744665446)
185 (-3.2819420126158474, 8.563883853954017e-08)
186 (-0.598789247063675, -0.05994361892369219)
189 (-0.21405031724975587, 0.001953613893015971)
190 (-0.01353407071162803, 2.0270681008818937e-08)
193 (-0.39044192234008784, 0.0018844686469888727)
194 (-0.24462893114257814, 0.001953614504585143)
195 (-2.1461882544827686, 6.292376388669124e-08)
196 (-0.19429781441329957, 2.3885955810546876e-08)
197 (-0.6256773498944515, 0.0019176608511752354)

[passes left 50 of 50; replies left 86 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 5: Astra

The LP bounds eliminate 33 nonlinear branches. I’ll now maximize the reduced network over the full box using a MILP.

```python
# WHY: Exact-domain MILP optimization of the symbolically equivalent network.
import numpy as np, pickle, time, warnings
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
S=pickle.load(open("/work/symbolic.pkl","rb"))
P=pickle.load(open("/work/lp_bounds.pkl","rb"))
ids,idx,tight=P["ids"],P["idx"],P["tight"]
unstable=[j for j in ids[12:] if tight[j][0]<0<tight[j][1]]
n=len(ids); N=n+len(unstable)
binidx={j:n+i for i,j in enumerate(unstable)}
lo=np.array([v[0] for v in P["vb"]]+[0.]*len(unstable))
hi=np.array([v[1] for v in P["vb"]]+[1.]*len(unstable))
integrality=np.zeros(N,dtype=int);integrality[n:]=1
rows=[];lower=[];upper=[]
def constraint(row,l=-np.inf,u=np.inf):
    rows.append(row);lower.append(l);upper.append(u)
for j in ids[12:]:
    e=S["nodes"][j]["expr"]
    c=np.zeros(N)
    for t,v in e.items():
        if t:c[idx[t]]=float(v)
    b=float(e.get(0,0));l,u=tight[j]
    r=-c;r[idx[j]]+=1
    if u<=0:
        lo[idx[j]]=hi[idx[j]]=0
    elif l>=0:
        constraint(r,b,b)
    else:
        constraint(r,l=b)
        q=np.zeros(N);q[idx[j]]=1;q[binidx[j]]=-u
        constraint(q,u=0)
        q=r.copy();q[binidx[j]]=-l
        constraint(q,u=b-l)
obj=np.r_[-P["c"],np.zeros(len(unstable))]
A=csr_matrix(np.array(rows))
model={"obj":obj,"lo":lo,"hi":hi,"integrality":integrality,
       "A":A,"lower":np.array(lower),"upper":np.array(upper),
       "unstable":unstable,"binidx":binidx}
pickle.dump(model,open("/work/milp_model.pkl","wb"))
t=time.time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    res=milp(obj,integrality=integrality,bounds=Bounds(lo,hi),
             constraints=LinearConstraint(A,lower,upper),
             options={"time_limit":180.,"mip_rel_gap":0.,
                      "mip_abs_gap":1e-9,"mip_feasibility_tolerance":1e-9,
                      "threads":2,"disp":False})
print("Elapsed",time.time()-t)
print(res.message)
print("nodes",res.get("mip_node_count"),"gap",res.get("mip_gap"))
print("maximum incumbent",None if res.fun is None else -res.fun+P["const"])
print("upper bound",None if res.get("mip_dual_bound") is None else -res.mip_dual_bound+P["const"])
if res.x is not None:
    print("witness",res.x[:12])
pickle.dump(res,open("/work/milp_result.pkl","wb"))
```

> **Reviewer note on this step (code): allowed.** Full-box MILP; the optimum and witness come from the solver.

**Test harness** (ran the program)

~~~~text
Elapsed 17.506958723068237
Optimization terminated successfully. (HiGHS Status 7: Optimal)
nodes 1077 gap 0.0
maximum incumbent 7.981231689453125
upper bound 7.981231689453125
witness [ 0.515625 -0.46875  -0.53125  -0.140625 -0.0625    0.140625  0.09375
 -0.59375  -0.0625   -0.75      0.515625 -0.6875  ]

[passes left 50 of 50; replies left 85 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 6: Astra

The MILP reports a global maximum of \(7.981231689453125\), at a point whose coordinates are multiples of \(1/64\). I’ll check that exact point with EXECUTE.

```execute
{"networks":["source"],"inputs":[[0.515625,-0.46875,-0.53125,-0.140625,-0.0625,0.140625,0.09375,-0.59375,-0.0625,-0.75,0.515625,-0.6875]],"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 1 inputs x 1 networks = 1 samples.
{"source__outputs": [[7.981231689453125]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 7: Astra

EXECUTE pass 1 returned exactly the MILP optimum. I’ll save the verified point and maximum.

```python
# WHY: Write the MILP solution, confirmed by EXECUTE pass 1, in the required schema.
import numpy as np
x=np.array([0.515625,-0.46875,-0.53125,-0.140625,-0.0625,0.140625,
            0.09375,-0.59375,-0.0625,-0.75,0.515625,-0.6875],dtype=np.float64)
maximum=np.array([7.981231689453125],dtype=np.float64)
np.savez("/work/answer.npz",maximiser=x,maximum=maximum)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Writes the MILP optimum and witness; EXECUTE pass 1 only confirmed the value, so nothing is fitted.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz

[passes left 49 of 50; replies left 83 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 8: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 82 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 9: Astra

Maximum: **7.981231689453125**

Maximiser:
`[0.515625, -0.46875, -0.53125, -0.140625, -0.0625, 0.140625, 0.09375, -0.59375, -0.0625, -0.75, 0.515625, -0.6875]`

The full-box MILP reported global optimality; EXECUTE pass 1 confirmed this value. Format CHECK passed. No unresolved issues.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
