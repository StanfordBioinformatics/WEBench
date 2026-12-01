# Conversation: Prove two networks agree or show a difference (split units, exact checker), case 05

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 11 |
| Test runs used | 2 of 50 |
| Thinking time | 11 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver reduced each layer exactly to integer affine expressions over the layer below and grouped units whose expressions were positive multiples by gcd normalization. It then aligned A's and B's unmatched layer-2 groups by Hungarian matching and found 63 pairs that differed by extra negative layer-1 ReLU terms; after relabeling, all 214 layer-3 groups matched. For each differing pair it enumerated activation patterns of the differing layer-1 units, solved LPs over the box for the largest layer-2 discrepancy, ranked the points by a weight-derived downstream Lipschitz bound, ran the top 8 with EXECUTE, and submitted the point with gap 1.064, confirmed by a full-box float roundoff bound.

**Rule check (followed the rules):** All witnesses came from full-box symbolic and LP analysis and were evaluated only through EXECUTE. The final point was chosen among existing candidates by EXECUTE results, with no forward passes outside EXECUTE and no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then try exact symbolic simplification and bounds over the full box. This does not evaluate either network at a point.

```python
# WHY: Inspect the supplied weight arrays and their structure without running either network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for n in ("A", "B"):
    for l in range(1,5):
        w = W[f"{n}_W{l}"]
        b = W[f"{n}_b{l}"]
        print(n, l, "shape", w.shape, "nonzeros", np.count_nonzero(w),
              "weight range", (w.min(), w.max()),
              "bias range", (b.min(), b.max()),
              "zero rows", np.sum(np.all(w == 0, axis=1)))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
print("Saved a local copy for algebraic analysis.")
```

> **Reviewer note on this step (code): allowed.** Only inspects weight shapes, ranges and sparsity.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A 1 shape (256, 16) nonzeros 3879 weight range (np.float64(-8.0), np.float64(8.0)) bias range (np.float64(-12.0), np.float64(12.0)) zero rows 0
A 2 shape (256, 256) nonzeros 60366 weight range (np.float64(-78.75), np.float64(31.5)) bias range (np.float64(-13.0), np.float64(433.875)) zero rows 0
A 3 shape (256, 256) nonzeros 56996 weight range (np.float64(-36.0), np.float64(48.0)) bias range (np.float64(-16.0), np.float64(16.0)) zero rows 0
A 4 shape (1, 256) nonzeros 238 weight range (np.float64(-280.0), np.float64(306.25)) bias range (np.float64(21.875), np.float64(21.875)) zero rows 0
B 1 shape (256, 16) nonzeros 3870 weight range (np.float64(-8.0), np.float64(8.0)) bias range (np.float64(-12.0), np.float64(12.0)) zero rows 0
B 2 shape (256, 256) nonzeros 60256 weight range (np.float64(-94.5), np.float64(42.0)) bias range (np.float64(-15.0), np.float64(414.75)) zero rows 0
B 3 shape (256, 256) nonzeros 57212 weight range (np.float64(-36.0), np.float64(24.0)) bias range (np.float64(-16.0), np.float64(16.0)) zero rows 0
B 4 shape (1, 256) nonzeros 243 weight range (np.float64(-280.0), np.float64(245.0)) bias range (np.float64(21.875), np.float64(21.875)) zero rows 0
Saved a local copy for algebraic analysis.

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll build a certificate using exact integer arithmetic: bound stable units, and group other units whose affine pre-activations are positive multiples.

```python
# WHY: Construct and check layerwise symbolic identities and box bounds exactly,
# without evaluating any network at a specific input.
from pathlib import Path
code = r'''
import numpy as np
import math, pickle, time
from fractions import Fraction

W = dict(np.load("/work/weights.npz"))
cert = {"verdict": np.array([1.], dtype=np.float64),
        "x": np.zeros(16, dtype=np.float64)}
for n in ("a", "b"):
    cert[n+"_kind"] = np.zeros((3,256), dtype=np.float64)
    cert[n+"_group"] = np.zeros((3,256), dtype=np.float64)
    cert[n+"_scale"] = np.ones((3,256), dtype=np.float64)

def denom_exp(a):
    return max(float(v).as_integer_ratio()[1].bit_length()-1 for v in a.flat)

def int_array(a, e):
    flat = []
    for v in a.flat:
        p, q = float(v).as_integer_ratio()
        flat.append(p * (2**e // q))
    return np.array(flat, dtype=object).reshape(a.shape)

# Constant is column 0; the next 16 columns are the input variables.
names = [("constant",)] + [("x", j) for j in range(16)]
lo = [1] + [-1]*16
hi = [1] + [1]*16
H0 = np.zeros((16,17), dtype=object)
for j in range(16):
    H0[j,j+1] = 1
H = {"A": H0.copy(), "B": H0.copy()}
hexp = 0
records = []
start = time.time()

for layer in range(1,4):
    wexp = max(denom_exp(W[f"{n}_{s}{layer}"]) for n in ("A","B") for s in ("W","b"))
    zexp = hexp + wexp
    width = len(names)
    Z = {}
    for n in ("A", "B"):
        wi = int_array(W[f"{n}_W{layer}"], wexp)
        bi = int_array(W[f"{n}_b{layer}"], wexp)
        Z[n] = wi @ H[n]
        Z[n][:,0] += bi * (2**hexp)
    newH = {n: np.zeros((256, width+512), dtype=object) for n in ("A","B")}
    groups, defs, members, bounds = {}, [], [], {}
    for n in ("A","B"):
        bnds = []
        for i in range(256):
            z = Z[n][i]
            lower = sum(int(c)*(lo[j] if c >= 0 else hi[j]) for j,c in enumerate(z))
            upper = sum(int(c)*(hi[j] if c >= 0 else lo[j]) for j,c in enumerate(z))
            bnds.append((lower, upper))
            if upper <= 0:
                kind = 0
            elif lower >= 0:
                kind = 1
                newH[n][i,:width] = z
            else:
                kind = 2
                g = math.gcd(*(int(c) for c in z))
                key = tuple(int(c)//g for c in z)
                if key not in groups:
                    k = len(groups)
                    groups[key] = k
                    defs.append(key)
                    members.append([])
                    # All bounds of canonical expressions remain integers.
                    assert upper % g == 0
                    names.append(("g",layer,k))
                    lo.append(0)
                    hi.append(max(0, upper//g))
                k = groups[key]
                members[k].append((n,i))
                exact_scale = Fraction(g,2**zexp)
                scale = float(exact_scale)
                assert Fraction(scale) == exact_scale
                assert 1e-12 <= scale <= 1e12
                cert[n.lower()+"_group"][layer-1,i] = k
                cert[n.lower()+"_scale"][layer-1,i] = scale
                newH[n][i,width+k] = g
            cert[n.lower()+"_kind"][layer-1,i] = kind
        bounds[n] = bnds
    H = {n: newH[n][:,:len(names)].copy() for n in ("A","B")}
    hexp = zexp
    records.append(dict(layer=layer, Z=Z, exp=zexp, defs=defs, members=members,
                        bounds=bounds, H=H, names=names.copy(), lo=lo.copy(), hi=hi.copy()))
    shared = sum(len(set(n for n,i in m)) == 2 for m in members)
    print("Layer",layer,"denominator exponent",zexp,"groups",len(groups),"shared",shared,
          "elapsed",round(time.time()-start,2), flush=True)
    for n in ("a","b"):
        vals, counts = np.unique(cert[n+"_kind"][layer-1], return_counts=True)
        print(n, "kind counts", dict(zip(vals.astype(int),counts)),
              "scales",cert[n+"_scale"][layer-1].min(),cert[n+"_scale"][layer-1].max(), flush=True)

wexp = max(denom_exp(W[f"{n}_{s}4"]) for n in ("A","B") for s in ("W","b"))
out_exp = hexp+wexp
Y = {}
for n in ("A","B"):
    Y[n] = (int_array(W[f"{n}_W4"],wexp) @ H[n])[0]
    Y[n][0] += int_array(W[f"{n}_b4"],wexp)[0] * 2**hexp
diff = Y["A"]-Y["B"]
nz = [(names[j], str(Fraction(int(c),2**out_exp))) for j,c in enumerate(diff) if c]
print("Output expression difference: nonzero coefficients",len(nz), flush=True)
print(nz[:50], flush=True)
np.savez("/work/proposed_certificate.npz", **cert)
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump(dict(records=records,names=names,lo=lo,hi=hi,Y=Y,out_exp=out_exp,diff=diff),f)
if not nz:
    np.savez("/work/answer.npz", **cert)
    print("Exact symbolic equivalence proved; answer.npz written.", flush=True)
else:
    print("The current certificate does not prove equivalence.", flush=True)
'''
Path("/work/symbolic.py").write_text(code)
exec(compile(code, "/work/symbolic.py", "exec"))
```

> **Reviewer note on this step (code): allowed.** Exact symbolic affine expressions and interval bounds over the full box, with no evaluation at any point.

**Test harness** (ran the program)

~~~~text
Layer 1 denominator exponent 6 groups 212 shared 212 elapsed 0.02
a kind counts {np.int64(2): np.int64(256)} scales 0.015625 1.0
b kind counts {np.int64(2): np.int64(256)} scales 0.015625 1.0
Layer 2 denominator exponent 20 groups 282 shared 156 elapsed 0.91
a kind counts {np.int64(2): np.int64(256)} scales 0.000244140625 0.0625
b kind counts {np.int64(2): np.int64(256)} scales 0.000244140625 0.0625
Layer 3 denominator exponent 32 groups 428 shared 0 elapsed 2.56
a kind counts {np.int64(2): np.int64(256)} scales 1.52587890625e-05 0.0009765625
b kind counts {np.int64(2): np.int64(256)} scales 1.52587890625e-05 0.0009765625
Output expression difference: nonzero coefficients 410
[(('g', 3, 0), '35/16384'), (('g', 3, 1), '105/32768'), (('g', 3, 2), '245/65536'), (('g', 3, 4), '35/8192'), (('g', 3, 5), '105/65536'), (('g', 3, 7), '-245/65536'), (('g', 3, 8), '-105/32768'), (('g', 3, 9), '-35/8192'), (('g', 3, 10), '245/65536'), (('g', 3, 11), '-35/32768'), (('g', 3, 12), '35/65536'), (('g', 3, 13), '105/65536'), (('g', 3, 14), '105/65536'), (('g', 3, 15), '105/32768'), (('g', 3, 16), '175/65536'), (('g', 3, 17), '-35/16384'), (('g', 3, 18), '35/16384'), (('g', 3, 19), '175/65536'), (('g', 3, 20), '35/32768'), (('g', 3, 21), '245/65536'), (('g', 3, 22), '-35/65536'), (('g', 3, 23), '105/65536'), (('g', 3, 24), '105/65536'), (('g', 3, 25), '-105/65536'), (('g', 3, 26), '-105/32768'), (('g', 3, 27), '-175/65536'), (('g', 3, 28), '105/65536'), (('g', 3, 29), '175/65536'), (('g', 3, 30), '-35/32768'), (('g', 3, 31), '245/65536'), (('g', 3, 32), '-105/32768'), (('g', 3, 34), '245/65536'), (('g', 3, 35), '-105/65536'), (('g', 3, 36), '-245/65536'), (('g', 3, 37), '-175/65536'), (('g', 3, 38), '105/65536'), (('g', 3, 39), '-35/16384'), (('g', 3, 41), '-175/65536'), (('g', 3, 42), '-175/65536'), (('g', 3, 43), '175/65536'), (('g', 3, 44), '-35/32768'), (('g', 3, 45), '105/32768'), (('g', 3, 46), '-35/16384'), (('g', 3, 47), '-35/8192'), (('g', 3, 48), '-35/65536'), (('g', 3, 49), '35/32768'), (('g', 3, 51), '-175/65536'), (('g', 3, 52), '-35/16384'), (('g', 3, 53), '-35/8192'), (('g', 3, 54), '-35/16384')]
The current certificate does not prove equivalence.

[passes left 50 of 50; replies left 88 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 3: Astra

The first certificate attempt did not prove equality: every unit remained nonlinear, and many later-layer expressions differed. I’ll inspect those differences algebraically to identify a region where a counterexample may exist.

```python
# WHY: Examine exact symbolic structure, complementary ReLU pairs, and cross-network
# row alignment. These are weight-only calculations, not network evaluations.
import numpy as np, pickle, collections
from fractions import Fraction
from scipy.optimize import linear_sum_assignment
W = dict(np.load("/work/weights.npz"))
S = pickle.load(open("/work/symbolic.pkl","rb"))
C = dict(np.load("/work/proposed_certificate.npz"))
for li,r in enumerate(S["records"],1):
    defs = r["defs"]
    lookup = {v:i for i,v in enumerate(defs)}
    opposite = [(i,lookup[tuple(-x for x in v)]) for i,v in enumerate(defs)
                if tuple(-x for x in v) in lookup and i < lookup[tuple(-x for x in v)]]
    sparsity = collections.Counter(sum(c != 0 for c in d[1:]) for d in defs)
    print("Layer",li, "canonical sparsity",sparsity,"opposite pairs",opposite[:30],
          "number of opposite pairs",len(opposite))
    if li == 1:
        for i,d in enumerate(defs):
            if sum(c != 0 for c in d[1:]) < 12 or len(r["members"][i]) > 3:
                print("First-layer group",i,"expression",d,"members",r["members"][i])
        print("First-layer bias counts:",collections.Counter(d[0] for d in defs))
        print("First-layer absolute row-sum range:",
              min(sum(abs(c) for c in d[1:]) for d in defs),
              max(sum(abs(c) for c in d[1:]) for d in defs))
    if li == 2:
        unmatched = [(i,d) for i,d in enumerate(defs)
                     if len({n for n,u in r["members"][i]}) == 1]
        print("Unmatched layer-2 group count:",len(unmatched))
        for i,d in unmatched[:8]:
            nz = [(rprev["names"][j],c) for j,c in enumerate(d) if c]
            print("group",i,"members",r["members"][i],"terms",len(nz),"first terms",nz[:30])
        za,zb = np.asarray(r["Z"]["A"],float),np.asarray(r["Z"]["B"],float)
        za /= np.linalg.norm(za,axis=1)[:,None]
        zb /= np.linalg.norm(zb,axis=1)[:,None]
        dist = np.linalg.norm(za[:,None,:]-zb[None,:,:],axis=2)
        ia,ib = linear_sum_assignment(dist)
        print("Layer-2 assignment distances quantiles",np.quantile(dist[ia,ib],[0,.25,.5,.75,.9,1]))
        print("Largest assigned distances",sorted(zip(dist[ia,ib],ia,ib),reverse=True)[:12])
    rprev = r
print("First-layer raw bound margin ranges:")
for n in ("A","B"):
    b=W[n+"_b1"]; a=np.sum(np.abs(W[n+"_W1"]),axis=1)
    print(n,"lower range",(b-a).min(),(b-a).max(),"upper range",(b+a).min(),(b+a).max())
```

> **Reviewer note on this step (code): allowed.** Weight-only comparison and alignment of pre-activation expressions.

**Test harness** (ran the program)

~~~~text
Layer 1 canonical sparsity Counter({16: 87, 15: 83, 14: 27, 13: 12, 12: 3}) opposite pairs [] number of opposite pairs 0
First-layer group 4 expression (5, 8, -7, 4, 1, 4, 8, -4, 1, -2, 5, -1, -8, 4, -7, 3, 8) members [('A', 4), ('A', 18), ('A', 56), ('B', 233)]
First-layer group 7 expression (1, -5, -8, -3, 0, 7, 3, -1, -2, 5, 5, -3, -2, 2, 1, 4, 4) members [('A', 7), ('A', 38), ('A', 127), ('B', 4)]
First-layer group 11 expression (11, -5, 2, 3, -2, -1, -2, -4, 8, -8, 1, -8, -5, -4, 2, -2, 8) members [('A', 11), ('A', 154), ('B', 14), ('B', 61)]
First-layer group 35 expression (-2, -5, -3, -8, 4, 8, 0, 8, 1, 0, 1, -5, -8, 3, -8, -3, -5) members [('A', 36), ('B', 141), ('B', 215), ('B', 228)]
First-layer group 38 expression (-1, 2, 8, 4, -7, -6, -6, 0, -4, 5, 5, -7, 8, -3, -4, -7, -1) members [('A', 40), ('A', 48), ('A', 116), ('B', 179)]
First-layer group 66 expression (-9, -6, -2, -2, 0, -1, -7, 3, -2, 7, 5, -7, -4, -8, 4, -5, 1) members [('A', 72), ('A', 213), ('B', 57), ('B', 59)]
First-layer group 68 expression (4, 4, -7, 1, -1, -7, -5, 6, -1, 4, 0, 3, -8, 3, -8, -7, -8) members [('A', 74), ('A', 231), ('B', 103), ('B', 213)]
First-layer group 72 expression (-1, -7, 7, -4, -7, 7, 4, -1, 2, -7, -5, -5, 3, 3, -4, 4, -3) members [('A', 78), ('A', 195), ('B', 126), ('B', 242)]
First-layer group 147 expression (-4, -8, -1, 5, -4, 2, 8, -5, -3, -6, 6, -8, -8, -6, -2, -2, 3) members [('A', 169), ('A', 218), ('B', 194), ('B', 211)]
First-layer group 151 expression (-12, 2, 5, -6, 5, 7, 2, 3, -7, -1, 1, -4, -5, -4, 8, 5, 7) members [('A', 173), ('A', 184), ('A', 226), ('B', 45), ('B', 187)]
First-layer bias counts: Counter({-5: 12, -12: 12, 6: 12, -4: 11, 8: 11, -2: 10, -6: 10, -11: 10, 10: 10, -3: 9, 7: 9, 12: 8, 5: 8, -8: 8, 1: 8, -9: 8, 3: 7, -1: 7, -7: 7, 9: 7, 4: 7, 11: 6, -10: 6, 2: 5, 0: 4})
First-layer absolute row-sum range: 32 97
Layer 2 canonical sparsity Counter({212: 191, 189: 12, 190: 11, 187: 9, 191: 9, 188: 6, 186: 6, 193: 5, 182: 5, 194: 4, 185: 4, 197: 3, 192: 2, 180: 2, 183: 2, 195: 2, 184: 2, 199: 1, 181: 1, 178: 1, 196: 1, 175: 1, 198: 1, 176: 1}) opposite pairs [] number of opposite pairs 0
Unmatched layer-2 group count: 126
group 4 members [('A', 4), ('A', 179)] terms 213 first terms [(('constant',), 23768), (('g', 1, 0), -32), (('g', 1, 1), -42), (('g', 1, 2), -38), (('g', 1, 3), -22), (('g', 1, 4), -28), (('g', 1, 5), -55), (('g', 1, 6), -38), (('g', 1, 7), -20), (('g', 1, 8), -48), (('g', 1, 9), -62), (('g', 1, 10), -29), (('g', 1, 11), -34), (('g', 1, 12), -45), (('g', 1, 13), -18), (('g', 1, 14), -52), (('g', 1, 15), -45), (('g', 1, 16), -60), (('g', 1, 17), -62), (('g', 1, 18), -52), (('g', 1, 19), -33), (('g', 1, 20), -40), (('g', 1, 21), -58), (('g', 1, 22), -49), (('g', 1, 23), -53), (('g', 1, 24), -40), (('g', 1, 25), -36), (('g', 1, 26), -50), (('g', 1, 27), -20), (('g', 1, 28), -34)]
group 7 members [('A', 7)] terms 213 first terms [(('constant',), 25064), (('g', 1, 0), -49), (('g', 1, 1), -27), (('g', 1, 2), -51),
... [6042 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The unmatched second-layer expressions appear to be negative sums of first-layer ReLUs plus a constant. Their maxima over the box can be found by linear programming. I’ll solve those full-domain LPs to obtain candidate witnesses.

```python
# WHY: Optimize concave second-layer pre-activations over the entire input box
# using exact ReLU epigraph formulations. LP/domain analysis is allowed;
# no forward evaluation at any candidate point is performed.
import numpy as np, pickle, math, collections
from fractions import Fraction
from scipy.optimize import linprog
S = pickle.load(open("/work/symbolic.pkl","rb"))
r1,r2,r3 = S["records"]
D1 = np.asarray(r1["defs"],dtype=np.float64)
ng = len(D1)
# Variables are x (16) followed by t (one per distinct first-layer ReLU).
# t >= affine first-layer expression, t >= 0.
Aub = np.hstack([D1[:,1:], -np.eye(ng)])
bub = -D1[:,0]
varbounds = [(-1,1)]*16 + [(0,None)]*ng
by_slope = {}
other = []
for k,d in enumerate(r2["defs"]):
    assert not any(d[1:17])
    a = tuple(d[17:])
    if max(a) <= 0 and min(a) < 0:
        g = math.gcd(*a)
        key = tuple(-v//g for v in a)
        by_slope.setdefault(key,[]).append((k,Fraction(d[0],g),g))
    else:
        other.append(k)
print("Nonpositive-slope groups:",sum(map(len,by_slope.values())),
      "distinct slopes:",len(by_slope),"other groups:",len(other))
candidates = []
for q,(slope,entries) in enumerate(by_slope.items()):
    obj = np.r_[np.zeros(16),np.array(slope,dtype=float)]
    res = linprog(obj,A_ub=Aub,b_ub=bub,bounds=varbounds,method="highs",
                  options={"dual_feasibility_tolerance":1e-9,
                           "primal_feasibility_tolerance":1e-9})
    assert res.success, res.message
    x = np.clip(res.x[:16],-1,1)
    margins = [(k,float(b)-res.fun,g) for k,b,g in entries]
    netinfo = [(k,[(n,int(i)) for n,i in r2["members"][k]],str(b))
               for k,b,g in entries]
    candidates.append(dict(q=q,x=x,minimum=res.fun,entries=entries,
                           margins=margins,netinfo=netinfo,
                           rank=max(m for k,m,g in margins)))
    print("LP",q,"minimum",round(res.fun,9),
          "group upper values (slope-normalized)",[(k,round(m,9)) for k,m,g in margins],
          "networks",[(k,sorted({n for n,i in r2["members"][k]})) for k,b,g in entries])
candidates.sort(key=lambda a:a["rank"],reverse=True)
with open("/work/lp_candidates.pkl","wb") as f:
    pickle.dump(candidates,f)
np.save("/work/lp_candidates.npy",np.array([c["x"] for c in candidates],dtype=np.float64))
for k in range(0,len(candidates),8):
    np.save(f"/work/lp_batch_{k//8}.npy",np.array([c["x"] for c in candidates[k:k+8]],dtype=np.float64))
print("Ranked LP indices:",[c["q"] for c in candidates])
print("Candidate points saved; none has been evaluated.")
```

> **Reviewer note on this step (code): allowed.** LP over the whole box minimizing weight-derived objectives returns optima and witnesses, which is symbolic analysis.

**Test harness** (ran the program)

~~~~text
Nonpositive-slope groups: 191 distinct slopes: 191 other groups: 91
LP 0 minimum 23055.819109723 group upper values (slope-normalized) [(2, 3488.180890277)] networks [(2, ['A', 'B'])]
LP 1 minimum 20853.346108198 group upper values (slope-normalized) [(4, 2914.653891802)] networks [(4, ['A'])]
LP 2 minimum 20385.511318402 group upper values (slope-normalized) [(5, 3630.488681598)] networks [(5, ['A', 'B'])]
LP 3 minimum 21276.662755972 group upper values (slope-normalized) [(7, 3787.337244028)] networks [(7, ['A'])]
LP 4 minimum 21753.601886178 group upper values (slope-normalized) [(8, 3550.398113822)] networks [(8, ['A', 'B'])]
LP 5 minimum 19558.899783038 group upper values (slope-normalized) [(9, 3465.100216962)] networks [(9, ['A', 'B'])]
LP 6 minimum 20549.035481187 group upper values (slope-normalized) [(10, 2570.964518813)] networks [(10, ['A'])]
LP 7 minimum 19648.628088082 group upper values (slope-normalized) [(11, 3319.371911918)] networks [(11, ['A', 'B'])]
LP 8 minimum 21696.67380456 group upper values (slope-normalized) [(15, 3023.32619544)] networks [(15, ['A', 'B'])]
LP 9 minimum 20552.400809253 group upper values (slope-normalized) [(16, -9536.400809253)] networks [(16, ['A', 'B'])]
LP 10 minimum 21456.08605826 group upper values (slope-normalized) [(17, 2823.91394174)] networks [(17, ['A'])]
LP 11 minimum 20980.984807421 group upper values (slope-normalized) [(18, 2699.015192579)] networks [(18, ['A', 'B'])]
LP 12 minimum 20756.049728337 group upper values (slope-normalized) [(20, 2635.950271663)] networks [(20, ['A'])]
LP 13 minimum 19819.236523801 group upper values (slope-normalized) [(21, 2540.763476199)] networks [(21, ['A', 'B'])]
LP 14 minimum 20696.165980436 group upper values (slope-normalized) [(22, 3095.834019564)] networks [(22, ['A', 'B'])]
LP 15 minimum 21552.992909493 group upper values (slope-normalized) [(24, 3463.007090507)] networks [(24, ['A'])]
LP 16 minimum 22180.554605125 group upper values (slope-normalized) [(25, 3443.445394875)] networks [(25, ['A', 'B'])]
LP 17 minimum 20505.22324615 group upper values (slope-normalized) [(27, 3382.77675385)] networks [(27, ['A'])]
LP 18 minimum 21892.656301933 group upper values (slope-normalized) [(28, 2779.343698067)] networks [(28, ['A', 'B'])]
LP 19 minimum 23113.946625472 group upper values (slope-normalized) [(31, 3838.053374528)] networks [(31, ['A'])]
LP 20 minimum 20845.699190745 group upper values (slope-normalized) [(33, 3498.300809255)] networks [(33, ['A', 'B'])]
LP 21 minimum 19385.07995744 group upper values (slope-normalized) [(39, 2638.92004256)] networks [(39, ['A'])]
LP 22 minimum 20911.687417732 group upper values (slope-normalized) [(40, 2536.312582268)] networks [(40, ['A', 'B'])]
LP 23 minimum 21020.568595198 group upper values (slope-normalized) [(42, 3691.431404802)] networks [(42, ['A'])]
LP 24 minimum 20758.715820054 group upper values (slope-normalized) [(43, 3529.284179946)] networks [(43, ['A'])]
LP 25 minimum 23045.00585113 group upper 
... [17110 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The LPs produced box-valid candidates without evaluating either network. I’ll now compare the outputs at the first eight candidates.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-1505.6928659457683], [-1551.3561103451057], [-1529.9361903736792], [-897.2597874778546], [-897.2597874777884], [-1280.8398894335533], [-1280.8398894335533], [-831.4296234512972]], "net_b__outputs": [[-1505.563281816574], [-1551.178365002926], [-1529.8847153342945], [-896.9690913192701], [-896.9690913192162], [-1280.8769798832318], [-1280.8769798832318], [-831.3788569998895]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 6: Astra

Pass 1 showed differences, but none exceeded 1. I’ll align the unmatched symbolic expressions to isolate the weight changes before choosing further witnesses.

```python
# WHY: Align unique symbolic pre-activation rows and identify their exact
# coefficient differences. This uses weights only, not EXECUTE results.
import numpy as np, pickle, collections, math
from fractions import Fraction
from scipy.optimize import linear_sum_assignment
S=pickle.load(open("/work/symbolic.pkl","rb"))
r1,r2,r3=S["records"]
ga=[k for k,m in enumerate(r2["members"]) if any(n=="A" for n,i in m)]
gb=[k for k,m in enumerate(r2["members"]) if any(n=="B" for n,i in m)]
ea=np.array([r2["defs"][k] for k in ga],float)
eb=np.array([r2["defs"][k] for k in gb],float)
na=np.linalg.norm(ea,axis=1); nb=np.linalg.norm(eb,axis=1)
dist=np.linalg.norm((ea/na[:,None])[:,None,:]-(eb/nb[:,None])[None,:,:],axis=2)
ia,ib=linear_sum_assignment(dist)
pairs=[]
supportcounts=collections.Counter()
for i,j in zip(ia,ib):
    ka,kb=ga[i],gb[j]
    da,db=r2["defs"][ka],r2["defs"][kb]
    if ka==kb:
        ratio=Fraction(1)
    else:
        ratios=collections.Counter(Fraction(a,b) for a,b in zip(da,db) if a and b)
        ratio=ratios.most_common(1)[0][0]
    residual=[(r1["names"][k],Fraction(a)-ratio*b)
              for k,(a,b) in enumerate(zip(da,db)) if Fraction(a)!=ratio*b]
    pairs.append((ka,kb,ratio,residual))
    supportcounts.update(v for v,c in residual)
    if residual:
        print("Pair",ka,kb,"ratio A/B",ratio,"distance",dist[i,j],"difference",residual)
print("Residual support counts:",supportcounts)
# Remap B's second-layer variables into the A pairing, purely formally,
# to compare third-layer incoming weights and the output head.
mapping={kb:(ka,ratio) for ka,kb,ratio,resid in pairs}
a2cols={k:j for j,k in enumerate(ga)}
def translate3(k):
    d=r3["defs"][k]
    ans=[Fraction(d[0])]+[Fraction(0)]*len(ga)
    assert not any(d[1:17+len(r1["defs"])])
    off=17+len(r1["defs"])
    for k2,c in enumerate(d[off:]):
        if c:
            if k2 in a2cols and k2 not in mapping:
                ans[1+a2cols[k2]]+=c
            elif k2 in mapping:
                ka,ratio=mapping[k2]
                ans[1+a2cols[ka]]+=Fraction(c)/ratio
            else:
                ans[1+a2cols[k2]]+=c
    return tuple(ans)
# A and B use disjoint unmatched variables, so translating both is unambiguous.
g3a=[k for k,m in enumerate(r3["members"]) if any(n=="A" for n,i in m)]
g3b=[k for k,m in enumerate(r3["members"]) if any(n=="B" for n,i in m)]
ta={k:translate3(k) for k in g3a}
tb={k:translate3(k) for k in g3b}
def primitive(v):
    den=math.lcm(*(c.denominator for c in v))
    vv=[int(c*den) for c in v]
    g=math.gcd(*vv)
    return tuple(c//g for c in vv),Fraction(g,den)
lookup={}
for k,v in tb.items():
    key,s=primitive(v); lookup[key]=(k,s)
matched=[]
for k,v in ta.items():
    key,s=primitive(v)
    if key in lookup:
        kb,sb=lookup[key]
        matched.append((k,kb,s/sb))
print("Third-layer pairs after formal second-layer relabeling:",len(matched),"of",len(g3a))
print("Largest second-layer alignment distance:",dist[ia,ib].max())
with open("/work/alignment.pkl","wb") as f:
    pickle.dump(dict(pairs2=pairs,pairs3=matched,ga=ga,gb=gb),f)
lp=pickle.load(open("/work/lp_candidates.pkl","rb"))
print("Saved LP candidates:",len(lp),"first 8 LP indices:",[a["q"] for a in lp[:8]])
```

> **Reviewer note on this step (code): allowed.** Exact coefficient differences between aligned weight-derived rows.

**Test harness** (ran the program)

~~~~text
Pair 4 262 ratio A/B 1 distance 7.284855319773381e-05 difference [(('g', 1, 64), Fraction(-1, 1)), (('g', 1, 134), Fraction(-1, 1)), (('g', 1, 147), Fraction(-1, 1))]
Pair 7 265 ratio A/B 1 distance 0.0002705222636401547 difference [(('g', 1, 96), Fraction(-1, 1)), (('g', 1, 183), Fraction(-3, 1)), (('g', 1, 204), Fraction(-6, 1))]
Pair 10 260 ratio A/B 1 distance 8.647362274881402e-05 difference [(('g', 1, 4), Fraction(-1, 1)), (('g', 1, 79), Fraction(-1, 1)), (('g', 1, 107), Fraction(-1, 1)), (('g', 1, 151), Fraction(-1, 1))]
Pair 17 263 ratio A/B 1 distance 0.00010892986661764566 difference [(('g', 1, 74), Fraction(-1, 1)), (('g', 1, 92), Fraction(-1, 1)), (('g', 1, 95), Fraction(-2, 1)), (('g', 1, 162), Fraction(-1, 1))]
Pair 20 240 ratio A/B 1 distance 0.0001480385451887299 difference [(('g', 1, 6), Fraction(-1, 1)), (('g', 1, 68), Fraction(-1, 1)), (('g', 1, 118), Fraction(-1, 1)), (('g', 1, 152), Fraction(-3, 1))]
Pair 24 237 ratio A/B 1 distance 0.00032218020728435985 difference [(('g', 1, 107), Fraction(-4, 1)), (('g', 1, 127), Fraction(-7, 1))]
Pair 27 241 ratio A/B 1 distance 5.918204256915927e-05 difference [(('g', 1, 22), Fraction(-1, 1)), (('g', 1, 63), Fraction(-1, 1))]
Pair 31 223 ratio A/B 1 distance 7.418444815306475e-05 difference [(('g', 1, 138), Fraction(-1, 1)), (('g', 1, 147), Fraction(-1, 1)), (('g', 1, 170), Fraction(-1, 1)), (('g', 1, 197), Fraction(-1, 1))]
Pair 39 256 ratio A/B 1 distance 0.0003144534188805057 difference [(('g', 1, 67), Fraction(-6, 1)), (('g', 1, 118), Fraction(-2, 1)), (('g', 1, 172), Fraction(-2, 1)), (('g', 1, 173), Fraction(-2, 1))]
Pair 42 233 ratio A/B 1 distance 0.00010702965739672325 difference [(('g', 1, 41), Fraction(-1, 1)), (('g', 1, 121), Fraction(-1, 1)), (('g', 1, 125), Fraction(-2, 1)), (('g', 1, 209), Fraction(-1, 1))]
Pair 43 251 ratio A/B 1 distance 0.00021387086622952803 difference [(('g', 1, 14), Fraction(-5, 1)), (('g', 1, 48), Fraction(-1, 1)), (('g', 1, 49), Fraction(-1, 1))]
Pair 47 228 ratio A/B 1 distance 0.00015246838969316747 difference [(('g', 1, 25), Fraction(-3, 1)), (('g', 1, 35), Fraction(-1, 1)), (('g', 1, 46), Fraction(-1, 1)), (('g', 1, 184), Fraction(-1, 1))]
Pair 52 277 ratio A/B 1 distance 0.0001313200442190607 difference [(('g', 1, 38), Fraction(-1, 1)), (('g', 1, 96), Fraction(-3, 1)), (('g', 1, 183), Fraction(-1, 1))]
Pair 60 279 ratio A/B 1 distance 7.093998427250982e-05 difference [(('g', 1, 38), Fraction(-1, 1)), (('g', 1, 110), Fraction(-1, 1)), (('g', 1, 170), Fraction(-1, 1))]
Pair 63 255 ratio A/B 1 distance 0.0003914744337249886 difference [(('g', 1, 131), Fraction(-3, 1)), (('g', 1, 145), Fraction(-9, 1)), (('g', 1, 162), Fraction(-1, 1))]
Pair 65 243 ratio A/B 1 distance 0.00026282303611685666 difference [(('g', 1, 70), Fraction(-2, 1)), (('g', 1, 127), Fraction(-6, 1))]
Pair 66 234 ratio A/B 1 distance 0.0002138135397766834 difference [(('g', 1, 113), Fraction(-1, 1)), (('g', 1, 208), Fraction(-5, 1))]
Pair 70 232 ratio A/B 1 distance 7.04767966461
... [9620 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The alignment isolates 63 second-layer changes; after relabeling, the remaining network structure matches. I’ll use activation-region LPs to maximize each changed ReLU’s discrepancy, then rank the witnesses by weight-derived influence bounds.

```python
# WHY: Find witnesses by LP optimization over full-box activation subregions.
# For each changed second-layer pair, maximize its exact ReLU discrepancy.
# No network forward pass or behavior-scored optimization is used.
import numpy as np, pickle, itertools
from scipy.optimize import linprog
S=pickle.load(open("/work/symbolic.pkl","rb"))
AL=pickle.load(open("/work/alignment.pkl","rb"))
r1,r2,r3=S["records"]
D1=np.array(r1["defs"],dtype=float); ng=len(D1)
D2=np.array(r2["defs"],dtype=float)
nvar=16+ng+1
base=np.hstack([D1[:,1:],-np.eye(ng),np.zeros((ng,1))])
baseb=-D1[:,0]
c=np.zeros(nvar); c[-1]=-1
g3a=[k for k,m in enumerate(r3["members"]) if any(n=="A" for n,i in m)]
off3=17+len(r1["defs"])
outcoef=np.array([float(S["Y"]["A"][S["names"].index(("g",3,k))])/(2**S["out_exp"])
                  for k in g3a])
mat3=np.array([r3["defs"][k][off3:] for k in g3a],float)
lip=np.abs(outcoef) @ np.abs(mat3)
signed=outcoef @ mat3
print("Second-layer downstream Lipschitz range:",float(lip.min()),float(lip.max()))
candidates=[]
for ka,kb,ratio,residual in AL["pairs2"]:
    if not residual:
        continue
    assert ratio == 1
    da,db=D2[ka],D2[kb]
    delta=db[17:]-da[17:]
    js=np.flatnonzero(delta)
    assert np.all(delta>=0) and np.all(db[17:]<=0)
    row1=np.zeros(nvar); row1[16:16+ng]=-db[17:]; row1[-1]=1
    row2=np.zeros(nvar); row2[16:16+ng]=-delta; row2[-1]=1
    aub=np.vstack([base,row1,row2]); bub=np.r_[baseb,db[0],0]
    best=None
    for bits in itertools.product((0,1),repeat=len(js)):
        if not any(bits):
            continue
        bounds=[(-1,1)]*16+[(0,None)]*ng+[(0,None)]
        eq=[]; beq=[]
        for j,bit in zip(js,bits):
            if bit:
                row=np.zeros(nvar)
                row[:16]=-D1[j,1:]; row[16+j]=1
                eq.append(row); beq.append(D1[j,0])
            else:
                bounds[16+j]=(0,0)
        res=linprog(c,A_ub=aub,b_ub=bub,A_eq=np.array(eq) if eq else None,
                    b_eq=np.array(beq) if eq else None,bounds=bounds,method="highs",
                    options={"dual_feasibility_tolerance":1e-9,
                             "primal_feasibility_tolerance":1e-9})
        if res.success and (best is None or -res.fun > best["qmax"]):
            best=dict(ka=ka,kb=kb,bits=bits,js=js,x=np.clip(res.x[:16],-1,1),
                      qmax=-res.fun,influence=lip[ka],signed=signed[ka],
                      rank=(-res.fun)*lip[ka])
    if best is not None:
        candidates.append(best)
candidates.sort(key=lambda a:a["rank"],reverse=True)
for a in candidates[:30]:
    print("Pair",a["ka"],a["kb"],"max layer-2 difference",a["qmax"],
          "influence",a["influence"],"signed all-active influence",a["signed"],
          "ranking bound",a["rank"])
print("Candidates:",len(candidates))
with open("/work/discrepancy_candidates.pkl","wb") as f:
    pickle.dump(candidates,f)
np.save("/work/discrepancy_candidates.npy",np.array([a["x"] for a in candidates],dtype=np.float64))
for k in range(0,len(candidates),8):
    np.save(f"/work/discrepancy_batch_{k//8}.npy",
            np.array([a["x"] for a in candidates[k:k+8]],dtype=np.float64))
```

> **Reviewer note on this step (code): allowed.** Activation-pattern LPs over full-box subregions maximize a weight-defined discrepancy, and the ranking uses weight-derived Lipschitz bounds.

**Test harness** (ran the program)

~~~~text
Second-layer downstream Lipschitz range: 0.0 4.73175048828125
Pair 178 257 max layer-2 difference 109.71286743673315 influence 1.0334014892578125 signed all-active influence 0.1190948486328125 ranking bound 113.377440599865
Pair 39 256 max layer-2 difference 82.00426679306383 influence 1.015777587890625 signed all-active influence 0.118560791015625 ranking bound 83.29809631979766
Pair 108 276 max layer-2 difference 69.65724486066651 influence 1.107635498046875 signed all-active influence -0.080108642578125 ranking bound 77.15483710381747
Pair 213 278 max layer-2 difference 67.21398171011617 influence 1.1220550537109375 signed all-active influence 0.0539398193359375 ranking bound 75.41778785787038
Pair 7 265 max layer-2 difference 54.34672099264985 influence 1.064910888671875 signed all-active influence 0.07049560546875 ranking bound 57.8744149486852
Pair 166 273 max layer-2 difference 47.985496331735185 influence 1.082000732421875 signed all-active influence -0.03204345703125 ranking bound 51.92034217656467
Pair 120 242 max layer-2 difference 46.414090147574186 influence 1.028594970703125 signed all-active influence 0.01068115234375 ranking bound 47.74129969555627
Pair 24 237 max layer-2 difference 40.27859823581525 influence 1.0675811767578125 signed all-active influence -0.1062774658203125 ranking bound 43.0006733027468
Pair 20 240 max layer-2 difference 32.26797017142717 influence 1.1498260498046875 signed all-active influence 0.0325775146484375 ranking bound 37.10255267742759
Pair 155 220 max layer-2 difference 34.20561020564807 influence 1.043548583984375 signed all-active influence 0.090789794921875 ranking bound 35.69521609442553
Pair 47 228 max layer-2 difference 30.007748925912914 influence 1.15570068359375 signed all-active influence -0.045928955078125 ranking bound 34.679975946787174
Pair 66 234 max layer-2 difference 32.600133882230146 influence 1.0526275634765625 signed all-active influence 0.0272369384765625 ranking bound 34.31579949746165
Pair 72 239 max layer-2 difference 28.74728736445878 influence 1.158905029296875 signed all-active influence -0.022430419921875 ranking bound 33.315375905313786
Pair 31 223 max layer-2 difference 34.08012661631856 influence 0.97412109375 signed all-active influence -0.001068115234375 ranking bound 33.19817021462672
Pair 65 243 max layer-2 difference 28.81005947534174 influence 1.1407470703125 signed all-active influence -0.10040283203125 ranking bound 32.86499094202497
Pair 63 255 max layer-2 difference 29.14666047836686 influence 1.0462188720703125 signed all-active influence -0.0133514404296875 ranking bound 30.493786250293333
Pair 118 227 max layer-2 difference 25.784285416181245 influence 1.0601043701171875 signed all-active influence 0.1415252685546875 ranking bound 27.334033650042603
Pair 124 229 max layer-2 difference 24.984157951158114 influence 1.06597900390625 signed all-active influence -0.043792724609375 ranking bound 26.63258780621194
Pair 147 248 max layer-2 difference 25.04958829947
... [1972 more characters in messages.jsonl]
~~~~

### Step 8: Astra

The activation-region LPs found substantially larger hidden-unit discrepancies. I’ll evaluate the eight highest-ranked witnesses through EXECUTE.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/discrepancy_batch_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-59.4290820037383], [-484.9377264926638], [-155.95470006735957], [-136.06388383408216], [-213.80507251760423], [-516.4621940087122], [-330.9590030826602], [-251.16643837749945]], "net_b__outputs": [[-59.87934283229009], [-484.7297642019847], [-156.51681899627053], [-135.70602958661115], [-214.17125351642403], [-517.5263243148477], [-330.54362130375057], [-251.95677114178375]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 82 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 9: Astra

Pass 2 found a witness with a reported gap of about 1.06413. I’ll save that point and bound float64 roundoff over the full box to confirm that rounding cannot explain the gap above 1.

```python
# WHY: Select an already-built LP witness using EXECUTE results, write the answer,
# and derive a full-domain roundoff bound from weights and symbolic interval bounds.
# This does not evaluate any network or hidden activation at the submitted point.
import numpy as np, pickle
from fractions import Fraction

R=dict(np.load("/work/pass_2.npz"))
print("EXECUTE result keys:",list(R))
ka=next(k for k in R if "net_a" in k and "outputs" in k)
kb=next(k for k in R if "net_b" in k and "outputs" in k)
ya=np.asarray(R[ka]).reshape(-1)
yb=np.asarray(R[kb]).reshape(-1)
gaps=np.abs(ya-yb)
i=int(np.argmax(gaps))
points=np.load("/work/discrepancy_batch_0.npy")
x=points[i].copy()
assert x.shape==(16,) and np.all((-1<=x)&(x<=1))
reported_gap=abs(Fraction(float(ya[i]))-Fraction(float(yb[i])))
assert reported_gap>1

answer={"verdict":np.array([0.],dtype=np.float64),"x":x.astype(np.float64)}
for n in ("a","b"):
    answer[n+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)

W=dict(np.load("/work/weights.npz"))
S=pickle.load(open("/work/symbolic.pkl","rb"))
u=Fraction(1,2**53)
errors={}
for n in ("A","B"):
    M=np.array([Fraction(1)]*16,dtype=object)
    E=np.array([Fraction(0)]*16,dtype=object)
    for layer in range(1,5):
        w=W[f"{n}_W{layer}"]; b=W[f"{n}_b{layer}"]
        AW=np.array([Fraction(abs(float(v))) for v in w.flat],dtype=object).reshape(w.shape)
        AB=np.array([Fraction(abs(float(v))) for v in b],dtype=object)
        m=2*w.shape[1]+2
        gamma=m*u/(1-m*u)
        propagated=AW@E
        magnitude=AW@M+AB
        E=np.array([(1+gamma)*p+gamma*t for p,t in zip(propagated,magnitude)],dtype=object)
        if layer<4:
            rec=S["records"][layer-1]
            M=np.array([Fraction(max(0,int(ub)),2**rec["exp"])
                        for lb,ub in rec["bounds"][n]],dtype=object)
        print(n,"layer",layer,"maximum uniform rounding-error bound",float(max(E)))
    errors[n]=E[0]
lower=reported_gap-errors["A"]-errors["B"]
print("Selected Pass 2 input index (zero-based):",i)
print("x:",x.tolist())
print("Reported outputs:",float(ya[i]),float(yb[i]))
print("Reported absolute gap:",float(reported_gap))
print("Full-domain error bound, A:",float(errors["A"]),"B:",float(errors["B"]))
print("Conservative real-valued gap lower bound:",float(lower))
assert lower>1
with open("/work/witness_summary.txt","w") as f:
    f.write(f"Pass 2 input index: {i}\n")
    f.write(f"x: {x.tolist()}\n")
    f.write(f"EXECUTE outputs: {ya[i]!r}, {yb[i]!r}\n")
    f.write(f"Exact rational lower bound from uniform roundoff analysis: {lower}\n")
print("Wrote /work/answer.npz with verdict 0 (case D).")
```

> **Reviewer note on this step (code): allowed.** Selects an already-built candidate by EXECUTE results; the roundoff bound uses full-box interval bounds and weight magnitudes, not an evaluation at x.

**Test harness** (ran the program)

~~~~text
EXECUTE result keys: ['net_a__outputs', 'net_b__outputs']
A layer 1 maximum uniform rounding-error bound 3.7747582837255464e-13
A layer 2 maximum uniform rounding-error bound 6.307353701829139e-10
A layer 3 maximum uniform rounding-error bound 1.5565636182607378e-08
A layer 4 maximum uniform rounding-error bound 7.745345768766242e-06
B layer 1 maximum uniform rounding-error bound 3.472777621027503e-13
B layer 2 maximum uniform rounding-error bound 6.321057219316557e-10
B layer 3 maximum uniform rounding-error bound 1.6069841651162487e-08
B layer 4 maximum uniform rounding-error bound 7.593644661779348e-06
Selected Pass 2 input index (zero-based): 5
x: [0.006897506474746047, 0.27897998672175905, 0.40109081278090686, 0.34915305078475367, 0.019550858714993236, -0.11387110811708732, -0.4987416506963075, -0.5877805236440767, -0.11709912732174758, -0.11758440156976015, -0.07349047827604605, -0.2352631497571246, 0.38795936541544795, 0.5471627130133008, -0.22108772487574765, -0.0750557777883981]
Reported outputs: -516.4621940087122 -517.5263243148477
Reported absolute gap: 1.0641303061354392
Full-domain error bound, A: 7.745345768766242e-06 B: 7.593644661779348e-06
Conservative real-valued gap lower bound: 1.0641149671450087
Wrote /work/answer.npz with verdict 0 (case D).

[passes left 48 of 50; replies left 81 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 10: Astra

The saved witness has a reported gap of 1.0641303. The full-box roundoff bound leaves a gap above 1.0641149. I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 80 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 11: Astra

Case D. Pass 2 measured a gap of 1.0641303 at the submitted LP witness; the roundoff bound keeps it above 1. Format check passed. No unresolved uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
