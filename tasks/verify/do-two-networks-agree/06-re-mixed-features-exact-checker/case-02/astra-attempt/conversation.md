# Conversation: Prove two networks agree or show a difference (re-mixed features, exact checker), case 02

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 16 |
| Test runs used | 4 of 50 |
| Thinking time | 13 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver propagated exact integer affine expressions layer by layer, replacing always-active units with their affine pre-activations and grouping positively proportional expressions across A and B. This isolated 104 layer-2 group pairs that differ in a few first-layer ReLU coefficients, while layer 3 and the output align exactly once those are mapped. For each pair it solved box LPs over the activation patterns of the differing layer-1 units to maximise the perturbation, ranked the LP witness points by weight-path influence, ran fixed batches through EXECUTE, and submitted the point with gap 1.785 (backed by a global roundoff bound) as case D.

**Rule check (followed the rules):** All code is symbolic or LP analysis over the full box, weight-only algebra, or analysis of EXECUTE results. The witness was selected from pre-built LP candidates that EXECUTE had run, with no fitting or outside execution.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then try the prescribed symbolic certificate check without evaluating either network at an input.

```python
# WHY: Inspect the supplied weight arrays and their sparsity for symbolic analysis.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "nonzero", np.count_nonzero(a),
          "min", a.min(), "max", a.max(),
          "distinct", len(np.unique(a)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
```


I’ll inspect the weights, then attempt the prescribed symbolic certificate check without evaluating either network at an input.

```python
# WHY: Inspect the supplied weights and sparsity to plan exact symbolic analysis.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "nonzero", np.count_nonzero(a),
          "min", a.min(), "max", a.max(),
          "distinct", len(np.unique(a)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Inspects weight statistics only, and the harness did not run it.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights and sparsity before attempting an exact symbolic certificate.

```python
# WHY: Inspect the supplied weights to plan symbolic analysis, without evaluating a network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "nonzero", np.count_nonzero(a),
          "min", a.min(), "max", a.max(),
          "distinct", len(np.unique(a)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Computes statistics of the weights only.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A_W1 (256, 16) float64 nonzero 3769 min -8.0 max 11.0 distinct 69
A_b1 (256,) float64 nonzero 251 min -85.0 max 85.0 distinct 90
A_W2 (256, 256) float64 nonzero 55681 min -238.0 max 160.0 distinct 1608
A_b2 (256,) float64 nonzero 256 min -199.21875 max 588.78125 distinct 254
A_W3 (256, 256) float64 nonzero 53848 min -232.0 max 208.0 distinct 373
A_b3 (256,) float64 nonzero 256 min -2973.75 max 3844.5625 distinct 256
A_W4 (1, 256) float64 nonzero 224 min -72.0 max 72.0 distinct 85
A_b4 (1,) float64 nonzero 1 min 617.90625 max 617.90625 distinct 1
B_W1 (256, 16) float64 nonzero 3764 min -26.0 max 20.0 distinct 75
B_b1 (256,) float64 nonzero 248 min -33.5 max 204.0 distinct 93
B_W2 (256, 256) float64 nonzero 56078 min -392.0 max 304.0 distinct 1593
B_b2 (256,) float64 nonzero 256 min -695.125 max 593.375 distinct 256
B_W3 (256, 256) float64 nonzero 53519 min -344.0 max 288.0 distinct 382
B_b3 (256,) float64 nonzero 256 min -2365.75 max 1412.0 distinct 255
B_W4 (1, 256) float64 nonzero 233 min -112.0 max 63.0 distinct 86
B_b4 (1,) float64 nonzero 1 min 5755.21875 max 5755.21875 distinct 1

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll propagate exact affine expressions over the whole box, classify units using interval bounds, and group positively proportional ReLU expressions shared by A and B.

```python
# WHY: Construct the requested certificate using exact symbolic algebra and box bounds, not point evaluations.
import numpy as np, math, pickle, time
from pathlib import Path

script = r'''
import numpy as np, math, pickle, time
from functools import reduce

W = dict(np.load("/work/weights_copy.npz"))
nets = ["A", "B"]
cert = {n: {"kind": np.zeros((3,256)), "group": np.zeros((3,256)),
            "scale": np.ones((3,256))} for n in nets}
variables = [("constant",), *[("x",i) for i in range(16)]]
upper = [1] + [1]*16
H = {n: np.eye(17, dtype=np.int64)[1:] for n in nets}
den = 1
history = []
groups_all = []
def dyadic_den(a):
    return max(float(v).as_integer_ratio()[1] for v in a.ravel())
def integerize(a,d):
    flat = [float(v).as_integer_ratio() for v in a.ravel()]
    vals = [p*(d//q) for p,q in flat]
    typ = np.int64 if max(map(abs,vals), default=0) < 2**62 else object
    return np.array(vals,dtype=typ).reshape(a.shape)
def matmul_exact(a,b):
    # This conservative estimate also bounds every intermediate partial sum.
    bound = max(sum(abs(int(v)) for v in r) for r in a) * max(map(abs,map(int,b.ravel())),default=0)
    if bound < 2**61 and a.dtype != object and b.dtype != object:
        return a @ b
    return a.astype(object) @ b.astype(object)
def box_bounds(row, ups):
    lo = int(row[0])-sum(abs(int(c)) for c in row[1:17])
    hi = int(row[0])+sum(abs(int(c)) for c in row[1:17])
    for c,u in zip(row[17:],ups[17:]):
        c = int(c)
        if c >= 0: hi += c*u
        else: lo += c*u
    return lo,hi

for layer in range(1,4):
    t=time.time()
    d = max(dyadic_den(W[f"{n}_{p}{layer}"]) for n in nets for p in ["W","b"])
    newden = den*d
    Z={}
    for n in nets:
        wi=integerize(W[f"{n}_W{layer}"],d)
        bi=integerize(W[f"{n}_b{layer}"],d)
        z=matmul_exact(wi,H[n])
        # Add bias using Python integers; retain int64 only if safe.
        z=z.astype(object)
        for i in range(256): z[i,0] += int(bi[i])*den
        if max(map(abs,map(int,z.ravel())),default=0) < 2**60:
            z=z.astype(np.int64)
        Z[n]=z
    group_map={}
    group_data=[]
    unit_gcd={}
    bounds={}
    for n in nets:
        bounds[n]=[]
        for i,row in enumerate(Z[n]):
            lo,hi=box_bounds(row,upper)
            bounds[n].append((lo,hi))
            if hi <= 0:
                kind=0
            elif lo >= 0:
                kind=1
            else:
                kind=2
                gcd=reduce(math.gcd,(abs(int(c)) for c in row))
                key=tuple(int(c)//gcd for c in row)
                if key not in group_map:
                    k=len(group_data)
                    group_map[key]=k
                    eu=max(0,box_bounds(key,upper)[1])
                    group_data.append({"e":key,"upper":eu,"first":(n,i)})
                k=group_map[key]
                s=gcd/newden
                p,q=float(s).as_integer_ratio()
                assert p*newden == gcd*q, ("non-exact scale",layer,n,i)
                assert 1e-12 <= s <= 1e12, ("scale range",layer,n,i,s)
                cert[n]["group"][layer-1,i]=k
                cert[n]["scale"][layer-1,i]=s
                unit_gcd[n,i]=gcd
            cert[n]["kind"][layer-1,i]=kind
    ng=len(group_data)
    assert ng<=512
    olddim=len(variables)
    newH={}
    for n in nets:
        h=np.zeros((256,olddim+ng),dtype=object)
        for i in range(256):
            kind=int(cert[n]["kind"][layer-1,i])
            if kind==1: h[i,:olddim]=Z[n][i]
            elif kind==2:
                k=int(cert[n]["group"][layer-1,i])
                h[i,olddim+k]=unit_gcd[n,i]
        if max(map(abs,map(int,h.ravel())),default=0)<2**60:
            h=h.astype(np.int64)
        newH[n]=h
    history.append({"layer":layer,"den":newden,"variables":list(variables),
                    "upper":list(upper),"Z":Z,"bounds":bounds,
                    "groups":group_data})
    variables += [("g",layer,k) for k in range(ng)]
    upper += [g["upper"] for g in group_data]
    groups_all.append(group_data)
    H=newH
    den=newden
    print("Layer",layer,"denominator",den,"groups",ng,
          "kinds",{n:np.bincount(cert[n]["kind"][layer-1].astype(int),minlength=3).tolist()
                   for n in nets},
          "max group upper",max((g["upper"] for g in group_data),default=0),
          "seconds",round(time.time()-t,3),flush=True)
d=max(dyadic_den(W[f"{n}_{p}4"]) for n in nets for p in ["W","b"])
Y={}
for n in nets:
    wi=integerize(W[f"{n}_W4"],d)
    bi=integerize(W[f"{n}_b4"],d)
    y=matmul_exact(wi,H[n]).astype(object)[0]
    y[0] += int(bi[0])*den
    Y[n]=y
outden=den*d
diff=Y["A"]-Y["B"]
nz=[(variables[j],int(v),outden) for j,v in enumerate(diff) if v]
print("Exact symbolic output difference nonzero terms:",len(nz))
print(nz[:80])
payload={"verdict":np.array([float(not nz)]),"x":np.zeros(16)}
for n,prefix in [("A","a"),("B","b")]:
    for field in ["kind","group","scale"]:
        payload[f"{prefix}_{field}"]=cert[n][field]
np.savez("/work/answer.npz",**payload)
with open("/work/symbolic_state.pkl","wb") as f:
    pickle.dump({"cert":cert,"history":history,"variables":variables,"upper":upper,
                 "H":H,"den":den,"Y":Y,"outden":outden,"diff":diff},f)
'''
Path("/work/symbolic.py").write_text(script)
exec(compile(script, "/work/symbolic.py", "exec"))
```

> **Reviewer note on this step (code): allowed.** Exact affine-expression propagation with interval bounds over the whole box; no concrete input is evaluated.

**Test harness** (ran the program)

~~~~text
Layer 1 denominator 64 groups 181 kinds {'A': [4, 12, 240], 'B': [6, 10, 240]} max group upper 102 seconds 0.031
Layer 2 denominator 1048576 groups 304 kinds {'A': [6, 14, 236], 'B': [4, 12, 240]} max group upper 21864 seconds 0.254
Layer 3 denominator 4294967296 groups 378 kinds {'A': [9, 7, 240], 'B': [5, 13, 238]} max group upper 9798900 seconds 0.446
Exact symbolic output difference nonzero terms: 372
[(('g', 2, 21), -1811939328, 1099511627776), (('g', 2, 34), 3623878656, 1099511627776), (('g', 2, 77), -4831838208, 1099511627776), (('g', 2, 107), 3623878656, 1099511627776), (('g', 2, 150), -3623878656, 1099511627776), (('g', 2, 153), 2415919104, 1099511627776), (('g', 2, 162), -1207959552, 1099511627776), (('g', 2, 163), -2415919104, 1099511627776), (('g', 2, 164), -1207959552, 1099511627776), (('g', 2, 165), -1207959552, 1099511627776), (('g', 2, 174), -3623878656, 1099511627776), (('g', 2, 201), -3623878656, 1099511627776), (('g', 2, 221), 4831838208, 1099511627776), (('g', 2, 227), 2415919104, 1099511627776), (('g', 2, 230), 3623878656, 1099511627776), (('g', 2, 278), 1207959552, 1099511627776), (('g', 2, 279), 1811939328, 1099511627776), (('g', 2, 289), -3623878656, 1099511627776), (('g', 2, 290), -2415919104, 1099511627776), (('g', 2, 294), 1207959552, 1099511627776), (('g', 2, 296), 3623878656, 1099511627776), (('g', 2, 298), 1207959552, 1099511627776), (('g', 3, 1), -1056964608, 1099511627776), (('g', 3, 2), -452984832, 1099511627776), (('g', 3, 3), -301989888, 1099511627776), (('g', 3, 4), -452984832, 1099511627776), (('g', 3, 5), 452984832, 1099511627776), (('g', 3, 7), -150994944, 1099511627776), (('g', 3, 8), -301989888, 1099511627776), (('g', 3, 9), -452984832, 1099511627776), (('g', 3, 10), 1056964608, 1099511627776), (('g', 3, 11), -452984832, 1099511627776), (('g', 3, 13), 1056964608, 1099511627776), (('g', 3, 14), 150994944, 1099511627776), (('g', 3, 15), -905969664, 1099511627776), (('g', 3, 16), -452984832, 1099511627776), (('g', 3, 17), 1056964608, 1099511627776), (('g', 3, 18), -754974720, 1099511627776), (('g', 3, 19), -301989888, 1099511627776), (('g', 3, 20), -452984832, 1099511627776), (('g', 3, 21), 905969664, 1099511627776), (('g', 3, 22), 301989888, 1099511627776), (('g', 3, 23), -1207959552, 1099511627776), (('g', 3, 24), -1207959552, 1099511627776), (('g', 3, 27), -150994944, 1099511627776), (('g', 3, 28), -1056964608, 1099511627776), (('g', 3, 29), -452984832, 1099511627776), (('g', 3, 30), -905969664, 1099511627776), (('g', 3, 31), -1056964608, 1099511627776), (('g', 3, 32), 301989888, 1099511627776), (('g', 3, 33), -754974720, 1099511627776), (('g', 3, 34), 1056964608, 1099511627776), (('g', 3, 35), 1207959552, 1099511627776), (('g', 3, 36), -452984832, 1099511627776), (('g', 3, 37), 1056964608, 1099511627776), (('g', 3, 38), 754974720, 1099511627776), (('g', 3, 39), -1207959552, 1099511627776), (('g', 3, 40), -452984832, 1099511627776), (('g', 3, 41), -1207959552, 1099511627776), (('g', 3, 42), 150994944, 1099
... [948 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The initial certificate attempt leaves unequal symbolic output expressions, so it does not yet decide the case. I’ll inspect where the symbolic alignment first fails.

```python
# WHY: Compare exact symbolic groups and weight-derived bounds to locate structural differences.
import numpy as np, pickle, collections
S=pickle.load(open("/work/symbolic_state.pkl","rb"))
W=np.load("/work/weights_copy.npz")
for l,hist in enumerate(S["history"],1):
    members=collections.defaultdict(list)
    for n in ["A","B"]:
        for i in range(256):
            if S["cert"][n]["kind"][l-1,i]==2:
                members[int(S["cert"][n]["group"][l-1,i])].append((n,i))
    categories=collections.Counter()
    for k,m in members.items():
        categories["".join(sorted(set(n for n,i in m)))] += 1
    print("LAYER",l,"group categories",categories,
          "sizes",collections.Counter(map(len,members.values())))
    if l==1:
        for k,g in enumerate(hist["groups"]):
            m=members[k]
            if len(set(n for n,i in m))==1:
                print("exclusive group",k,"members",m,"e",g["e"])
        print("first 12 shared:")
        shown=0
        for k,g in enumerate(hist["groups"]):
            if len(set(n for n,i in members[k]))==2 and shown<12:
                print(k,members[k],g["e"])
                shown+=1
for n in ["A","B"]:
    rad=np.abs(W[n+"_W1"]).sum(axis=1)
    ratio=np.divide(W[n+"_b1"],rad,out=np.zeros_like(rad),where=rad>0)
    print(n,"b/radius quantiles",np.quantile(ratio,[0,.1,.25,.5,.75,.9,1]))
```

> **Reviewer note on this step (code): allowed.** Compares symbolic groups and weight ratios.

**Test harness** (ran the program)

~~~~text
LAYER 1 group categories Counter({'AB': 181}) sizes Counter({2: 95, 3: 57, 4: 26, 5: 3})
first 12 shared:
0 [('A', 0), ('B', 113)] (-6, -8, -7, -2, 3, 6, 1, 3, 7, 7, 5, 2, 6, 2, -7, -1, 7)
1 [('A', 1), ('B', 174)] (-2, -8, 5, -4, -4, -7, 1, 5, -8, 4, -5, 2, -7, -8, 0, -1, -1)
2 [('A', 2), ('A', 4), ('A', 136), ('B', 92)] (2, 8, 7, -2, 3, -5, 1, -6, 0, 1, -4, 3, -8, -5, -8, -5, -5)
3 [('A', 3), ('B', 246), ('B', 250)] (-2, 1, -3, -4, -1, 6, -1, 4, 1, -8, 4, -4, 0, 5, 0, 5, 6)
4 [('A', 5), ('A', 63), ('A', 97), ('B', 111)] (-1, -2, -5, -6, -3, 0, 0, 8, 6, -8, 1, -7, -2, -7, 1, 2, 7)
5 [('A', 6), ('A', 90), ('B', 235)] (9, 8, -4, -1, -8, -6, -3, -3, -3, 6, 0, 6, 4, 5, -8, 8, 7)
6 [('A', 7), ('A', 193), ('B', 11)] (6, 7, -7, -8, 3, -8, -8, -4, -7, 1, -1, -5, 0, -2, -6, -5, 7)
7 [('A', 8), ('A', 29), ('B', 248)] (3, -1, -3, 3, -1, 3, 4, 1, -8, 4, -1, 2, -4, 7, -2, -4, -1)
8 [('A', 10), ('A', 237), ('B', 34), ('B', 169)] (-8, 6, 6, 1, 3, -5, -1, -4, 7, 1, 1, 3, -4, -5, -2, 6, -1)
9 [('A', 11), ('A', 141), ('B', 87), ('B', 106)] (-1, 4, -8, 1, 0, -4, 7, 2, -2, -1, -8, 3, -4, 8, 3, -1, 6)
10 [('A', 12), ('B', 25), ('B', 59), ('B', 79)] (-7, -4, 7, 4, 3, -1, 8, -3, 5, -7, -3, 6, 5, 5, 0, -7, -7)
11 [('A', 13), ('B', 149), ('B', 200)] (-4, 6, 7, 1, 8, 2, -1, -3, 4, -7, 4, 3, 0, -2, 1, -1, -2)
LAYER 2 group categories Counter({'A': 104, 'B': 104, 'AB': 96}) sizes Counter({1: 175, 2: 90, 3: 35, 4: 4})
LAYER 3 group categories Counter({'A': 189, 'B': 189}) sizes Counter({1: 288, 2: 80, 3: 10})
A b/radius quantiles [-1.05633803 -0.13849432 -0.07017544  0.01156108  0.09594595  0.15517241
  1.05333333]
B b/radius quantiles [-1.09090909 -0.15       -0.08727621  0.          0.09333333  0.1539751
  1.04494382]

[passes left 50 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

All first-layer nonlinear groups match across the networks. The first differences appear in layer 2; I’ll compare those expressions to identify their algebraic source.

```python
# WHY: Align unmatched symbolic expressions using their coefficients and inspect exact residuals.
import numpy as np, pickle, collections
from scipy.optimize import linear_sum_assignment
S=pickle.load(open("/work/symbolic_state.pkl","rb"))
for l in [2,3]:
    h=S["history"][l-1]
    members=collections.defaultdict(list)
    for n in ["A","B"]:
        for i in range(256):
            if S["cert"][n]["kind"][l-1,i]==2:
                members[int(S["cert"][n]["group"][l-1,i])].append((n,i))
    eks=np.array([g["e"] for g in h["groups"]],dtype=float)
    print("layer",l,"nonzero e counts",collections.Counter(np.count_nonzero(eks,axis=1)))
    print("layer",l,"x part nonzero",np.count_nonzero(eks[:,1:17],axis=1).min(),
          np.count_nonzero(eks[:,1:17],axis=1).max())
    only={}
    for n in ["A","B"]:
        only[n]=[k for k,m in members.items() if set(a for a,i in m)=={n}]
    a,b=eks[only["A"]],eks[only["B"]]
    an=np.linalg.norm(a,axis=1); bn=np.linalg.norm(b,axis=1)
    sim=(a/an[:,None])@(b/bn[:,None]).T
    ri,ci=linear_sum_assignment(-sim)
    print("assigned cosine min/quantiles/max",np.quantile(sim[ri,ci],[0,.1,.5,.9,1]))
    if l==2:
        pairs=[]
        for ia,ib in zip(ri,ci):
            ka,kb=only["A"][ia],only["B"][ib]
            ea=np.array(h["groups"][ka]["e"],dtype=object)
            eb=np.array(h["groups"][kb]["e"],dtype=object)
            # Find the common coordinate ratio that matches most coordinates exactly.
            from fractions import Fraction
            ratios=collections.Counter(Fraction(int(eb[j]),int(ea[j]))
                for j in range(len(ea)) if ea[j] and eb[j] and int(ea[j])*int(eb[j])>0)
            r,count=ratios.most_common(1)[0]
            residual=[(h["variables"][j],int(eb[j])*r.denominator-int(ea[j])*r.numerator)
                      for j in range(len(ea)) if int(eb[j])*r.denominator != int(ea[j])*r.numerator]
            pairs.append((ka,kb,r,residual,sim[ia,ib]))
        print("residual term counts",collections.Counter(len(p[3]) for p in pairs))
        for p in sorted(pairs,key=lambda p:len(p[3]))[:20]:
            print("pair",p[0],members[p[0]],p[1],members[p[1]],"ratio",p[2],
                  "cosine",p[4],"residual",p[3][:24])
        pickle.dump(pairs,open("/work/layer2_pairs.pkl","wb"))
        print("example e",h["groups"][only["A"][0]]["e"])
```

> **Reviewer note on this step (code): allowed.** Aligns weight-derived expressions by cosine and exact ratios.

**Test harness** (ran the program)

~~~~text
layer 2 nonzero e counts Counter({np.int64(182): 237, np.int64(183): 7, np.int64(181): 7, np.int64(174): 6, np.int64(179): 6, np.int64(175): 6, np.int64(176): 6, np.int64(184): 5, np.int64(180): 5, np.int64(177): 4, np.int64(178): 4, np.int64(170): 3, np.int64(172): 2, np.int64(188): 1, np.int64(167): 1, np.int64(171): 1, np.int64(185): 1, np.int64(169): 1, np.int64(186): 1})
layer 2 x part nonzero 0 16
assigned cosine min/quantiles/max [0.99999937 0.99999983 0.99999997 0.99999999 1.        ]
residual term counts Counter({3: 41, 4: 35, 2: 28})
pair 1 [('A', 2)] 205 [('B', 17), ('B', 67), ('B', 87)] ratio 1 cosine 0.9999999786430546 residual [(('g', 1, 23), -3), (('g', 1, 63), -3)]
pair 3 [('A', 4)] 265 [('B', 158)] ratio 1 cosine 0.9999999525505804 residual [(('g', 1, 75), -3), (('g', 1, 177), -5)]
pair 4 [('A', 5)] 277 [('B', 187)] ratio 1 cosine 0.9999999741811283 residual [(('g', 1, 60), -4), (('g', 1, 64), -2)]
pair 7 [('A', 9)] 253 [('B', 121)] ratio 1 cosine 0.9999999931734163 residual [(('g', 1, 57), -1), (('g', 1, 98), -2)]
pair 21 [('A', 26)] 279 [('B', 193)] ratio 1 cosine 0.9999999977272644 residual [(('g', 1, 35), -1), (('g', 1, 114), -1)]
pair 28 [('A', 34)] 273 [('B', 176)] ratio 1 cosine 0.9999999897472979 residual [(('g', 1, 66), -2), (('g', 1, 174), -2)]
pair 48 [('A', 59)] 239 [('B', 93)] ratio 1 cosine 0.9999999864146015 residual [(('g', 1, 6), -1), (('g', 1, 40), -3)]
pair 57 [('A', 69)] 207 [('B', 21)] ratio 1 cosine 0.999999975111521 residual [(('g', 1, 18), -3), (('g', 1, 23), -3)]
pair 66 [('A', 78)] 297 [('B', 239)] ratio 1 cosine 0.9999999977133037 residual [(('g', 1, 112), -1), (('g', 1, 160), -1)]
pair 76 [('A', 90), ('A', 254)] 246 [('B', 103), ('B', 204)] ratio 1 cosine 0.9999999511159584 residual [(('g', 1, 10), -5), (('g', 1, 110), -3)]
pair 87 [('A', 102)] 215 [('B', 44), ('B', 255)] ratio 1 cosine 0.9999999659113041 residual [(('g', 1, 80), -1), (('g', 1, 99), -5)]
pair 100 [('A', 116)] 241 [('B', 96)] ratio 1 cosine 0.999999992660759 residual [(('g', 1, 16), -1), (('g', 1, 120), -2)]
pair 101 [('A', 118)] 202 [('B', 7)] ratio 1 cosine 0.9999996690265118 residual [(('g', 1, 146), -4), (('g', 1, 153), -15)]
pair 132 [('A', 156)] 283 [('B', 211)] ratio 1 cosine 0.9999999895479803 residual [(('g', 1, 56), -3), (('g', 1, 60), -1)]
pair 134 [('A', 159)] 259 [('B', 147)] ratio 1 cosine 0.9999999116018278 residual [(('g', 1, 55), -3), (('g', 1, 83), -8)]
pair 136 [('A', 161)] 256 [('B', 132)] ratio 1 cosine 0.9999999055314198 residual [(('g', 1, 32), -6), (('g', 1, 97), -6)]
pair 140 [('A', 166)] 271 [('B', 173)] ratio 1 cosine 0.9999999934604282 residual [(('g', 1, 53), -1), (('g', 1, 89), -2)]
pair 146 [('A', 176), ('A', 228)] 285 [('B', 214)] ratio 1 cosine 0.9999999466414702 residual [(('g', 1, 78), -6), (('g', 1, 97), -2)]
pair 163 [('A', 198)] 227 [('B', 62)] ratio 1 cosine 0.9999999577285059 residual [(('g', 1, 1), -6), (('g', 1, 97), -1)]
pair 168 [('A', 205)] 276 [('B', 185)] ratio 1 cosine 0.9999999884348613 r
... [1825 more characters in messages.jsonl]
~~~~

### Step 6: Astra

Many unmatched layer-2 expressions have a positive constant and only negative ReLU coefficients. Their maxima over the box can be found by linear programming. I’ll use those bounds to locate potentially active differences.

```python
# WHY: Solve global box LPs for concave layer-2 expressions; these are bounds and LP witnesses, not forward evaluations.
import numpy as np, pickle, collections, time
from scipy.optimize import linprog
S=pickle.load(open("/work/symbolic_state.pkl","rb"))
h1,h2=S["history"][:2]
E1=np.array([g["e"] for g in h1["groups"]],dtype=float)
m=len(E1)
# Variables: x[16], t[m], with t >= 0 and t >= each first-layer affine form.
Aub=np.hstack([E1[:,1:],-np.eye(m)])
bub=-E1[:,0]
bounds=[(-1,1)]*16+[(0,None)]*m
members=collections.defaultdict(list)
for n in ["A","B"]:
    for i in range(256):
        if S["cert"][n]["kind"][1,i]==2:
            members[int(S["cert"][n]["group"][1,i])].append((n,i))
stats=collections.Counter()
results=[]
t0=time.time()
for k,g in enumerate(h2["groups"]):
    e=np.array(g["e"],dtype=float)
    if np.all(e[17:]<=0):
        stats["concave"]+=1
        c=-np.r_[e[1:17],e[17:]]
        # Rescaling keeps the LP coefficients moderate.
        norm=max(1,np.max(np.abs(c)))
        r=linprog(c/norm,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
        assert r.success,r.message
        mx=e[0]-r.fun*norm
        results.append({"group":k,"maximum":mx,"x":r.x[:16],
                        "members":members[k],"expression":tuple(g["e"])})
        stats["concave_max_positive" if mx>1e-7 else "concave_max_nonpositive"]+=1
    else: stats["nonconcave"]+=1
print("LP stats",stats,"seconds",time.time()-t0)
for r in sorted(results,key=lambda r:r["maximum"],reverse=True)[:25]:
    print("group",r["group"],"max primitive preactivation",r["maximum"],"members",r["members"])
print("max quantiles",np.quantile([r["maximum"] for r in results],[0,.1,.5,.9,1]))
pickle.dump(results,open("/work/concave_lps.pkl","wb"))
# Fix a batch of diagnostic candidates using only LP-derived bounds.
ordered=sorted(results,key=lambda r:r["maximum"],reverse=True)
cand=np.array([r["x"] for r in ordered[:8]])
np.save("/work/lp_candidates.npy",np.clip(cand,-1,1))
print("Saved 8 LP-derived candidate inputs.")
```

> **Reviewer note on this step (code): allowed.** Global LPs over the full box return optima and witnesses; the witnesses are then run through EXECUTE.

**Test harness** (ran the program)

~~~~text
LP stats Counter({'concave': 232, 'concave_max_positive': 216, 'nonconcave': 72, 'concave_max_nonpositive': 16}) seconds 4.10487961769104
group 49 max primitive preactivation 3222.8249815734016 members [('A', 60)]
group 280 max primitive preactivation 3222.8249815734016 members [('B', 196)]
group 103 max primitive preactivation 3093.1207580739065 members [('A', 121)]
group 233 max primitive preactivation 3093.1207580739065 members [('B', 76)]
group 21 max primitive preactivation 3074.8940689585615 members [('A', 26)]
group 279 max primitive preactivation 3074.8940689585615 members [('B', 193)]
group 163 max primitive preactivation 3045.328391510582 members [('A', 198)]
group 227 max primitive preactivation 3045.328391510582 members [('B', 62)]
group 162 max primitive preactivation 3011.9197800265392 members [('A', 197)]
group 294 max primitive preactivation 3011.9197800265392 members [('B', 229)]
group 133 max primitive preactivation 2994.7757448326884 members [('A', 158), ('A', 218)]
group 216 max primitive preactivation 2994.7757448326884 members [('B', 45)]
group 102 max primitive preactivation 2979.129087116904 members [('A', 119), ('A', 237)]
group 260 max primitive preactivation 2979.129087116904 members [('B', 148)]
group 168 max primitive preactivation 2971.17933580506 members [('A', 205)]
group 276 max primitive preactivation 2971.17933580506 members [('B', 185)]
group 128 max primitive preactivation 2969.3652117205384 members [('A', 150), ('B', 159)]
group 154 max primitive preactivation 2963.811430198075 members [('A', 185)]
group 250 max primitive preactivation 2963.811430198075 members [('B', 114)]
group 132 max primitive preactivation 2934.354991179738 members [('A', 156)]
group 283 max primitive preactivation 2934.354991179738 members [('B', 211)]
group 267 max primitive preactivation 2933.911579472846 members [('B', 162), ('B', 192)]
group 108 max primitive preactivation 2933.911579472835 members [('A', 127)]
group 55 max primitive preactivation 2915.532098547086 members [('A', 67)]
group 257 max primitive preactivation 2915.532098547086 members [('B', 141), ('B', 163)]
max quantiles [-9041.93906844  2013.74444512  2489.56100596  2915.53209855
  3222.82498157]
Saved 8 LP-derived candidate inputs.

[passes left 50 of 50; replies left 84 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 7: Astra

The LPs found positive global maxima for many differing layer-2 expressions. I’ll evaluate the fixed LP-derived candidates through EXECUTE to see whether any already witnesses an output gap above 1.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_candidates.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-53.51502796910745], [-53.51502796910745], [49.531841817975305], [49.531841817975305], [107.89777601567636], [107.89777601567636], [-0.7329005171510516], [-0.7329005171510516]], "net_b__outputs": [[-53.681175929034], [-53.681175929034], [49.27128232265295], [49.27128232265295], [108.01436589343211], [108.01436589343211], [-0.483172573617594], [-0.483172573617594]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 83 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 8: Astra

Pass 1 showed gaps below 1, so none of those points is a valid witness. I’ll trace how the layer-2 coefficient changes propagate into the last hidden layer.

```python
# WHY: Align later-layer weight expressions algebraically to isolate perturbations and plan a global constraint solve.
import numpy as np, pickle, collections, math
from fractions import Fraction
from scipy.optimize import linear_sum_assignment
S=pickle.load(open("/work/symbolic_state.pkl","rb"))
pairs=pickle.load(open("/work/layer2_pairs.pkl","rb"))
h2,h3=S["history"][1:]
mapping={kb:(ka,r) for ka,kb,r,res,sim in pairs}
for k in range(len(h2["groups"])):
    mapping.setdefault(k,(k,Fraction(1)))
P=[]
for g in h3["groups"]:
    p=[Fraction(0) for _ in h3["variables"]]
    for j,(var,v) in enumerate(zip(h3["variables"],g["e"])):
        if var[0]=="g" and var[1]==2:
            ka,r=mapping[var[2]]
            dest=h3["variables"].index(("g",2,ka))
            p[dest]+=int(v)*r
        else:
            p[j]+=int(v)
    P.append(p)
members=collections.defaultdict(list)
for n in ["A","B"]:
    for i in range(256):
        if S["cert"][n]["kind"][2,i]==2:
            members[int(S["cert"][n]["group"][2,i])].append((n,i))
only={n:[k for k,m in members.items() if set(a for a,i in m)=={n}] for n in ["A","B"]}
a=np.array([P[k] for k in only["A"]],float)
b=np.array([P[k] for k in only["B"]],float)
sim=(a/np.linalg.norm(a,axis=1)[:,None])@(b/np.linalg.norm(b,axis=1)[:,None]).T
ii,jj=linear_sum_assignment(-sim)
pairs3=[]
for ia,ib in zip(ii,jj):
    ka,kb=only["A"][ia],only["B"][ib]
    ea,eb=P[ka],P[kb]
    ratios=collections.Counter(eb[j]/ea[j] for j in range(len(ea))
                               if ea[j] and eb[j] and ea[j]*eb[j]>0)
    r,count=ratios.most_common(1)[0]
    res=[(h3["variables"][j],eb[j]-r*ea[j]) for j in range(len(ea)) if eb[j]!=r*ea[j]]
    pairs3.append((ka,kb,r,res,sim[ia,ib]))
print("Projected layer3 cosine quantiles",np.quantile(sim[ii,jj],[0,.1,.5,.9,1]))
print("Residual sizes",collections.Counter(len(p[3]) for p in pairs3))
for p in sorted(pairs3,key=lambda p:len(p[3]),reverse=True)[:10]:
    print("pair",p[0],members[p[0]],p[1],members[p[1]],"r",p[2],"residual",p[3][:20])
print("L2 scale quantiles")
for n in ["A","B"]:
    print(n,np.quantile(S["cert"][n]["scale"][1][S["cert"][n]["kind"][1]==2],[0,.1,.5,.9,1]))
# Project the symbolic output difference with both alignments (diagnostic algebra only).
mp={("g",2,kb):(("g",2,ka),r) for ka,kb,r,res,sim in pairs}
mp.update({("g",3,kb):(("g",3,ka),r) for ka,kb,r,res,sim in pairs3})
proj=collections.defaultdict(Fraction)
for var,coef in zip(S["variables"],S["diff"]):
    dest,r=mp.get(var,(var,Fraction(1)))
    proj[dest]+=int(coef)*r/S["outden"]
print("Projected output residual",[(v,c) for v,c in proj.items() if c][:80])
pickle.dump(pairs3,open("/work/layer3_pairs.pkl","wb"))
```

> **Reviewer note on this step (code): allowed.** Pure algebra on symbolic weight expressions.

**Test harness** (ran the program)

~~~~text
Projected layer3 cosine quantiles [1. 1. 1. 1. 1.]
Residual sizes Counter({0: 189})
pair 0 [('A', 0), ('A', 68)] 269 [('B', 94)] r 1 residual []
pair 1 [('A', 1)] 238 [('B', 55)] r 1 residual []
pair 2 [('A', 2), ('A', 184)] 234 [('B', 49)] r 1 residual []
pair 3 [('A', 3), ('A', 32), ('A', 43)] 352 [('B', 209)] r 1 residual []
pair 4 [('A', 4)] 344 [('B', 198), ('B', 206)] r 1 residual []
pair 5 [('A', 5), ('A', 147), ('A', 208)] 276 [('B', 101)] r 1 residual []
pair 6 [('A', 6), ('A', 174), ('A', 186)] 203 [('B', 15)] r 1 residual []
pair 7 [('A', 7)] 191 [('B', 3)] r 1 residual []
pair 8 [('A', 8)] 345 [('B', 199)] r 1 residual []
pair 9 [('A', 9)] 201 [('B', 13)] r 1 residual []
L2 scale quantiles
A [0.00024414 0.00048828 0.00390625 0.03125    0.0625    ]
B [0.00024414 0.00024414 0.00390625 0.03125    0.0625    ]
Projected output residual []

[passes left 49 of 50; replies left 82 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 9: Astra

The layer-3 and output coefficients align exactly once the 104 layer-2 perturbations are abstracted away. I’ll solve box LPs that maximize each perturbation, then rank their witnesses using weight-only path bounds.

```python
# WHY: Use activation-region LPs over the full box to maximize individual ReLU perturbations, with no network evaluations.
import numpy as np, pickle, collections, itertools, time
from scipy.optimize import linprog
S=pickle.load(open("/work/symbolic_state.pkl","rb"))
pairs=pickle.load(open("/work/layer2_pairs.pkl","rb"))
h1,h2,h3=S["history"]
E1=np.array([g["e"] for g in h1["groups"]],float)
m=len(E1)
base=np.hstack([E1[:,1:],-np.eye(m),np.zeros((m,1))])
baseb=-E1[:,0]
bounds=[(-1,1)]*16+[(0,None)]*m+[(0,None)]
idxout={v:i for i,v in enumerate(S["variables"])}
idx3={v:i for i,v in enumerate(h3["variables"])}
# Lipschitz path bound for the A-side function of each primitive layer-2 group.
influences={}
for ka,kb,r,res,sim in pairs:
    assert r==1
    inf=abs(float(S["Y"]["A"][idxout[("g",2,ka)]])/S["outden"])
    signed=float(S["Y"]["A"][idxout[("g",2,ka)]])/S["outden"]
    for j,g in enumerate(h3["groups"]):
        c=float(S["Y"]["A"][idxout[("g",3,j)]])/S["outden"]
        v=int(g["e"][idx3[("g",2,ka)]])
        inf+=abs(c*v)
        signed+=c*v
    influences[ka]=(inf,signed)
t0=time.time()
results=[]
for pairindex,(ka,kb,r,res,sim) in enumerate(pairs):
    ea=np.array(h2["groups"][ka]["e"],float)
    eb=np.array(h2["groups"][kb]["e"],float)
    d=ea-eb
    assert np.all(d[:17]==0) and np.all(d[17:]>=0)
    assert np.all(ea[17:]<=0), (ka,"not concave")
    changed=np.flatnonzero(d[17:])
    best=None
    for active in itertools.product([False,True],repeat=len(changed)):
        if not any(active): continue
        # eta <= e_A(x,t), with t >= relu(first-layer affine).
        extra=[np.r_[-ea[1:17],-ea[17:],1.0]]
        extrab=[ea[0]]
        delta=np.zeros(17)
        for j,on in zip(changed,active):
            sgn=-1 if on else 1
            extra.append(np.r_[sgn*E1[j,1:],np.zeros(m+1)])
            extrab.append(-sgn*E1[j,0])
            if on: delta += d[17+j]*E1[j]
        # eta <= delta, exact on the selected activation region.
        extra.append(np.r_[-delta[1:],np.zeros(m),1.0])
        extrab.append(delta[0])
        A=np.vstack([base,extra]); b=np.r_[baseb,extrab]
        c=np.zeros(17+m); c[-1]=-1
        lp=linprog(c,A_ub=A,b_ub=b,bounds=bounds,method="highs")
        if lp.success and (best is None or -lp.fun>best["gap"]):
            best={"ka":ka,"kb":kb,"gap":-lp.fun,"x":lp.x[:16],
                  "changed":changed.tolist(),"pattern":active,
                  "influence":influences[ka]}
    if best is not None:
        best["score"]=best["gap"]*influences[ka][0]
        results.append(best)
print("Solved perturbation LPs in",time.time()-t0,"seconds; feasible pairs",len(results))
for rr in sorted(results,key=lambda rr:rr["score"],reverse=True)[:16]:
    print({k:v for k,v in rr.items() if k!="x"})
pickle.dump(results,open("/work/perturbation_lps.pkl","wb"))
ordered=sorted(results,key=lambda rr:rr["score"],reverse=True)
np.save("/work/perturbation_candidates.npy",
        np.clip(np.array([rr["x"] for rr in ordered[:8]]),-1,1))
```

> **Reviewer note on this step (code): allowed.** Activation-region LPs over the whole box; the ranking scores come from weights only.

**Test harness** (ran the program)

~~~~text
Solved perturbation LPs in 18.162994146347046 seconds; feasible pairs 104
{'ka': 8, 'kb': 262, 'gap': 133.28069117300606, 'changed': [16, 71, 89, 112], 'pattern': (True, False, True, False), 'influence': (0.229888916015625, 0.002471923828125), 'score': 30.639753619575643}
{'ka': 185, 'kb': 251, 'gap': 132.76736542507535, 'changed': [15, 155], 'pattern': (False, True), 'influence': (0.2278289794921875, 0.0232086181640625), 'score': 30.248253374661257}
{'ka': 92, 'kb': 208, 'gap': 124.23206824181071, 'changed': [41, 83, 146, 170], 'pattern': (True, False, False, False), 'influence': (0.2313995361328125, 0.0017852783203125), 'score': 28.747242963974905}
{'ka': 42, 'kb': 301, 'gap': 106.81667139413491, 'changed': [2, 76, 92, 172], 'pattern': (True, False, True, False), 'influence': (0.2449951171875, -0.0296630859375), 'score': 26.169562925784764}
{'ka': 24, 'kb': 217, 'gap': 103.97039226123144, 'changed': [109, 146, 179], 'pattern': (True, False, False), 'influence': (0.23236083984375, 0.006317138671875), 'score': 24.158647664703864}
{'ka': 106, 'kb': 243, 'gap': 106.90599098716964, 'changed': [76, 167, 179], 'pattern': (False, True, False), 'influence': (0.2164306640625, 0.04449462890625), 'score': 23.137734621612765}
{'ka': 133, 'kb': 216, 'gap': 91.95048318312979, 'changed': [22, 97, 160], 'pattern': (True, False, False), 'influence': (0.2390899658203125, 0.0067291259765625), 'score': 21.984437881415722}
{'ka': 131, 'kb': 210, 'gap': 91.73820064768151, 'changed': [41, 42, 101], 'pattern': (False, True, False), 'influence': (0.2278289794921875, -0.0141448974609375), 'score': 20.900620634010814}
{'ka': 112, 'kb': 293, 'gap': 82.05418684399605, 'changed': [36, 99, 100, 171], 'pattern': (False, True, False, False), 'influence': (0.2440338134765625, 0.0193634033203125), 'score': 20.02399612725874}
{'ka': 177, 'kb': 204, 'gap': 86.76515787879418, 'changed': [55, 110, 177], 'pattern': (True, False, False), 'influence': (0.228240966796875, 0.016204833984375), 'score': 19.80336351853948}
{'ka': 3, 'kb': 265, 'gap': 84.65627475216867, 'changed': [75, 177], 'pattern': (True, True), 'influence': (0.23345947265625, 0.015655517578125), 'score': 19.76380926068391}
{'ka': 34, 'kb': 289, 'gap': 83.7715252363667, 'changed': [36, 41, 75], 'pattern': (True, False, False), 'influence': (0.2300262451171875, 0.0015106201171875), 'score': 19.269649397861144}
{'ka': 163, 'kb': 227, 'gap': 77.34213326182777, 'changed': [1, 97], 'pattern': (True, False), 'influence': (0.2448577880859375, -0.0138702392578125), 'score': 18.93782367633896}
{'ka': 85, 'kb': 219, 'gap': 86.03000932263255, 'changed': [57, 140, 148], 'pattern': (False, True, True), 'influence': (0.2187652587890625, -0.0086517333984375), 'score': 18.82037725309117}
{'ka': 142, 'kb': 218, 'gap': 77.33544064197955, 'changed': [55, 74, 75, 112], 'pattern': (True, False, False, False), 'influence': (0.239776611328125, 0.000274658203125), 'score': 18.543229892701213}
{'ka': 162, 'kb': 294, 'gap': 70.03244509517819, 'cha
... [212 more characters in messages.jsonl]
~~~~

### Step 10: Astra

I’ll test the eight fixed witnesses ranked highest by the LP gap and weight-only path bound.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/perturbation_candidates.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-117.81972151227001], [-72.67538332657819], [-53.564949257061016], [-56.87968113882084], [-129.67837797931566], [-181.0848922469288], [-108.93457474168235], [-167.0821185880593]], "net_b__outputs": [[-118.09707125962541], [-72.83433734603113], [-53.102983962131475], [-56.23279012962121], [-129.7915741834904], [-181.87962720040014], [-109.1155248062405], [-166.87131451190544]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 80 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 11: Astra

Pass 2’s largest gap was about 0.795, still below the required threshold. I’ll test more of the already-built LP witnesses, ordered by their weight-derived signed path influence.

```python
# WHY: Arrange existing LP witnesses using weight-only influence scores, without fitting to EXECUTE results.
import numpy as np, pickle, math, json
R=pickle.load(open("/work/perturbation_lps.pkl","rb"))
used={r["ka"] for r in sorted(R,key=lambda r:r["score"],reverse=True)[:8]}
remaining=sorted([r for r in R if r["ka"] not in used],
                 key=lambda r:abs(r["gap"]*r["influence"][1]),reverse=True)
manifest=[]
for j in range(0,len(remaining),8):
    batch=remaining[j:j+8]
    path=f"/work/remaining_candidates_{j//8:02d}.npy"
    np.save(path,np.clip(np.array([r["x"] for r in batch]),-1,1))
    manifest.append({"path":path,"groups":[r["ka"] for r in batch],
                     "signed_scores":[r["gap"]*r["influence"][1] for r in batch]})
print(json.dumps(manifest,indent=2))
json.dump(manifest,open("/work/candidate_manifest.json","w"))
```

> **Reviewer note on this step (code): allowed.** Orders existing LP witnesses by weight-derived scores, not by behavior.

**Test harness** (ran the program)

~~~~text
[
  {
    "path": "/work/remaining_candidates_00.npy",
    "groups": [
      169,
      107,
      146,
      158,
      199,
      174,
      134,
      112
    ],
    "signed_scores": [
      -2.076782489920913,
      -1.9011589831161921,
      1.8422457399193632,
      1.734874185937257,
      1.6870240638836356,
      -1.6348406648827136,
      1.595607961206527,
      1.5888483139805754
    ]
  },
  {
    "path": "/work/remaining_candidates_01.npy",
    "groups": [
      57,
      177,
      181,
      110,
      18,
      3,
      97,
      46
    ],
    "signed_scores": [
      -1.4346197525650024,
      1.4060149790539462,
      1.403909264751756,
      1.3950286539709118,
      -1.3255433287613683,
      1.3253377974811562,
      -1.2801589705905967,
      1.273802732138393
    ]
  },
  {
    "path": "/work/remaining_candidates_02.npy",
    "groups": [
      58,
      48,
      163,
      41,
      5,
      7,
      49,
      138
    ],
    "signed_scores": [
      -1.207491139989603,
      -1.1550609688771365,
      -1.0727538930511695,
      -1.0292855944404358,
      -0.9488340858777146,
      -0.8662400846815266,
      0.8493131605120061,
      -0.8431209444190336
    ]
  },
  {
    "path": "/work/remaining_candidates_03.npy",
    "groups": [
      87,
      153,
      192,
      156,
      61,
      123,
      85,
      63
    ],
    "signed_scores": [
      0.8387429934356322,
      0.8200283695453038,
      -0.8067858076624577,
      0.7982562734982535,
      0.7670639378155575,
      -0.7499257235417707,
      -0.7443087049245095,
      -0.7400308074502623
    ]
  },
  {
    "path": "/work/remaining_candidates_04.npy",
    "groups": [
      129,
      100,
      109,
      101,
      27,
      179,
      127,
      173
    ],
    "signed_scores": [
      -0.7398642362080013,
      0.724125817559715,
      -0.6980716244096647,
      -0.6826464962106183,
      -0.6786013703000574,
      0.6729587639862267,
      -0.6668478034555041,
      0.6483559515470236
    ]
  },
  {
    "path": "/work/remaining_candidates_05.npy",
    "groups": [
      139,
      119,
      111,
      108,
      65,
      4,
      165,
      1
    ],
    "signed_scores": [
      -0.6428829894029963,
      -0.6344580499398157,
      -0.6100471866351894,
      -0.5855157560400286,
      -0.5800886991784411,
      0.5691750865407925,
      -0.5608800199792062,
      -0.5601677140681534
    ]
  },
  {
    "path": "/work/remaining_candidates_06.npy",
    "groups": [
      196,
      33,
      94,
      102,
      193,
      140,
      132,
      159
    ],
    "signed_scores": [
      -0.5476516241286715,
      -0.5465916567797025,
      0.5410774309497721,
      0.530909646663922,
      0.527768490269511,
      0.5255243467753482,
      0.5127070045726223,
      -0.48719823542695356
    ]
  },
  {
    "path": "/work/remaining_candidates_07.npy",
    "groups": [
      198,
      184,
      14,
      143,
      84,
      16,
      51,
      98
    ],
    "signed_sc
... [1922 more characters in messages.jsonl]
~~~~

### Step 12: Astra

I’ll evaluate the next fixed batch of LP witnesses.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/remaining_candidates_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-145.25199243304894], [-153.7513398574947], [-114.95630676857263], [-126.51384766802516], [-58.38519415506437], [-90.85629951967314], [-129.73075499346953], [-81.20766385017373]], "net_b__outputs": [[-144.43232627899124], [-153.01210471534432], [-114.66131907933959], [-127.2062281934559], [-59.22870618700654], [-90.40972784161931], [-130.35592287670443], [-80.93208086610593]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 78 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 13: Astra

Pass 3 also stayed below 1. I’ll evaluate the next precomputed batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/remaining_candidates_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[15.580164513084128], [-190.53408157211356], [-201.9368220359679], [-182.62906233313356], [-105.49718503779047], [-140.41763582806914], [-169.5723696951643], [-109.88947866533806]], "net_b__outputs": [[14.404476130494004], [-192.31920273839205], [-202.60853372499332], [-183.387190039879], [-105.28537122083526], [-140.05359040926214], [-169.1112480813954], [-109.63945741262705]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 77 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 14: Astra

Pass 4 found a gap of about 1.785 at its second input. I’ll save that witness and compute a whole-box roundoff bound from the weights to check that rounding cannot account for the margin above 1.

```python
# WHY: Save an EXECUTE-tested counterexample and bound floating-point error globally from weights, without forward evaluation.
import numpy as np
from fractions import Fraction
from pathlib import Path

P=np.load("/work/pass_4.npz")
print("Pass-4 arrays:",P.files)
ya=float(np.asarray(P["net_a__outputs"]).reshape(-1)[1])
yb=float(np.asarray(P["net_b__outputs"]).reshape(-1)[1])
x=np.load("/work/remaining_candidates_01.npy")[1].astype(np.float64)
assert x.shape==(16,) and np.all(np.abs(x)<=1)

# Standard absolute-error bound for binary64 dot products.
# Magnitude bounds are propagated over the ENTIRE input box, not at x.
W=np.load("/work/weights_copy.npz")
u=Fraction(1,2**53)
rho=Fraction(0)
for fanin in [16,256,256,256]:
    gamma=(2*fanin+4)*u/(1-(2*fanin+4)*u)
    rho=(1+rho)*(1+gamma)-1
error_bounds={}
for n in ["A","B"]:
    M=[Fraction(1)]*16
    for layer in range(1,5):
        matrix=W[f"{n}_W{layer}"]
        bias=W[f"{n}_b{layer}"]
        M=[abs(Fraction(float(b)))+
           sum((abs(Fraction(float(w)))*v for w,v in zip(row,M)),Fraction(0))
           for row,b in zip(matrix,bias)]
    error_bounds[n]=rho*M[0]
    print(n,"global output magnitude bound",float(M[0]),
          "global roundoff bound",float(error_bounds[n]))
measured_gap=abs(Fraction(ya)-Fraction(yb))
guaranteed_gap=measured_gap-error_bounds["A"]-error_bounds["B"]
print("EXECUTE outputs:",repr(ya),repr(yb))
print("Measured absolute gap:",float(measured_gap))
print("Gap lower bound after global roundoff allowance:",float(guaranteed_gap))
assert guaranteed_gap>1

answer={"verdict":np.array([0.0]),"x":x}
for prefix in ["a","b"]:
    answer[prefix+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[prefix+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[prefix+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)
print("Witness x:",x.tolist())
print("Saved",Path("/work/answer.npz").stat().st_size,"bytes")
```

> **Reviewer note on this step (code): allowed.** Takes an existing witness from the EXECUTE results; the magnitude bound is propagated over the whole box, not at x.

**Test harness** (ran the program)

~~~~text
Pass-4 arrays: ['net_a__outputs', 'net_b__outputs']
A global output magnitude bound 48081215.896565914 global roundoff bound 8.455530273750926e-06
B global output magnitude bound 39017156.873028755 global roundoff bound 6.86153095307115e-06
EXECUTE outputs: -190.53408157211356 -192.31920273839205
Measured absolute gap: 1.7851211662784863
Gap lower bound after global roundoff allowance: 1.7851058492172593
Witness x: [0.2961413975112562, -0.481881902982624, 0.6059280323799746, 0.07511368628040994, 0.8845626042829708, -0.5055024206253105, 0.23129616640870793, -0.4189147758324146, -0.38374715658273956, 0.29165922109461606, 0.010958792131571327, 0.6378921976071655, -0.1928666599259004, 0.3138511429289826, 0.2129186365730885, -0.055999101746052486]
Saved 38974 bytes

[passes left 46 of 50; replies left 76 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 15: Astra

The saved witness has a measured gap of 1.785121; the global roundoff bound leaves a gap above 1.785105. I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 46 of 50; replies left 75 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 16: Astra

Case D: the networks differ. Pass 4 measured a gap of 1.785121 at the saved witness; the global roundoff bound leaves it above 1.785105. Format CHECK passed. No remaining uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
