# Conversation: Prove two networks agree or show a difference (split units, exact checker), case 04

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 17 |
| Test runs used | 2 of 50 |
| Thinking time | 16 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver reduced both networks exactly to integer affine forms, grouping units by primitive (gcd-normalized) proportional expressions. All layer-1 groups were shared, and layer 3 and the output matched exactly after relabeling, but 102 layer-2 group pairs differed in 2-4 nonnegative coefficients. For each such pair it solved LPs over the activation patterns of the differing layer-1 units to maximize the pair's discrepancy, ranked the witnesses by peak times downstream path sensitivity, ran the top 8 on both networks, and submitted the one with |Δ|≈1.095 (case D), backed by a componentwise roundoff bound.

**Rule check (followed the rules):** All computations were weight-only algebra, full-box LP/region analysis, or analysis of EXECUTE results; no forward pass outside EXECUTE and no fitting occurred. The counterexample was chosen from pre-built LP witnesses using pass 2.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then try exact affine normalization and box bounds to build an equivalence certificate.

```python
# WHY: Inspect the supplied weights and their structure without evaluating either network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("Keys:", list(W.keys()))
for name in W:
    a = W[name]
    nz = a[a != 0]
    print(name, a.shape, a.dtype, "nonzero", len(nz),
          "range", (float(a.min()), float(a.max())),
          "unique", len(np.unique(a)))
print("work files:", [p.name for p in Path("/work").iterdir()])
```


I’ll inspect the weights, then try exact affine normalization and box bounds to build an equivalence certificate.

```python
# WHY: Inspect the supplied weights and their structure without evaluating either network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("Keys:", list(W.keys()))
for name in W:
    a = W[name]
    nz = a[a != 0]
    print(name, a.shape, a.dtype, "nonzero", len(nz),
          "range", (float(a.min()), float(a.max())),
          "unique", len(np.unique(a)))
print("work files:", [p.name for p in Path("/work").iterdir()])
```

> **Reviewer note on this step (code): allowed.** The block only gathers weight statistics, and the harness did not run it because the reply held two blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weight structure without evaluating either network.

```python
# WHY: Inspect the supplied arrays to plan an exact algebraic comparison.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("Keys:", list(W.keys()))
for name in W:
    a = W[name]
    nz = a[a != 0]
    print(name, a.shape, a.dtype, "nonzero", len(nz),
          "range", (float(a.min()), float(a.max())),
          "unique", len(np.unique(a)))
print("work files:", [p.name for p in Path("/work").iterdir()])
```

> **Reviewer note on this step (code): allowed.** Inspecting weight arrays is a weight-only computation.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
Keys: ['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A_W1 (256, 16) float64 nonzero 3862 range (-8.0, 8.0) unique 65
A_b1 (256,) float64 nonzero 248 range (-12.0, 12.0) unique 84
A_W2 (256, 256) float64 nonzero 60297 range (-79.5, 38.75) unique 1536
A_b2 (256,) float64 nonzero 253 range (-15.0, 402.0) unique 214
A_W3 (256, 256) float64 nonzero 56573 range (-42.0, 60.0) unique 203
A_b3 (256,) float64 nonzero 243 range (-16.0, 16.0) unique 95
A_W4 (1, 256) float64 nonzero 235 range (-44.0, 44.0) unique 83
A_b4 (1,) float64 nonzero 1 range (4.8125, 4.8125) unique 1
B_W1 (256, 16) float64 nonzero 3860 range (-8.0, 8.0) unique 65
B_b1 (256,) float64 nonzero 249 range (-12.0, 12.0) unique 78
B_W2 (256, 256) float64 nonzero 60243 range (-93.0, 48.0) unique 1513
B_b2 (256,) float64 nonzero 254 range (-16.0, 459.75) unique 215
B_W3 (256, 256) float64 nonzero 56698 range (-30.0, 28.0) unique 199
B_b3 (256,) float64 nonzero 247 range (-15.0, 14.0) unique 96
B_W4 (1, 256) float64 nonzero 236 range (-44.0, 66.0) unique 79
B_b4 (1,) float64 nonzero 1 range (4.8125, 4.8125) unique 1
work files: ['_public.npz', '_block.py']

[passes left 50 of 50; replies left 88 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 3: Astra

I’ll classify units using exact box bounds and group ReLUs whose symbolic pre-activations are positively proportional.

```python
# WHY: Construct the prescribed certificate using exact integer affine algebra over the full box.
import numpy as np
from pathlib import Path
np.savez("/work/weights.npz", **W)
script = r'''
import numpy as np, math, pickle, time
from functools import reduce
from fractions import Fraction
t0 = time.time()
f = np.load("/work/weights.npz")
D = max(float(v).as_integer_ratio()[1] for name in f.files for v in np.unique(f[name]))
Q = {}
for name in f.files:
    a = f[name]
    vals = []
    for v in a.flat:
        p,q = float(v).as_integer_ratio()
        vals.append(p*(D//q))
    Q[name] = np.array(vals, dtype=object).reshape(a.shape)
print("Common weight denominator:", D, flush=True)
cert = {}
for n in "AB":
    cert[n] = dict(kind=np.zeros((3,256)), group=np.zeros((3,256)), scale=np.ones((3,256)))
H = {n: np.pad(np.eye(16, dtype=object), ((0,0),(1,0))) for n in "AB"}
P = 1
ubs = [None]*17
history = []
for layer in range(1,4):
    m = len(ubs)
    newP = D*P
    groups = {}
    canonical = []
    newubs = []
    Zs, records = {}, {}
    for n in "AB":
        Z = Q[f"{n}_W{layer}"] @ H[n]
        Z[:,0] += Q[f"{n}_b{layer}"]*P
        Zs[n] = Z
        records[n] = []
        for i,z in enumerate(Z):
            radius = sum(abs(v) for v in z[1:17])
            lo = z[0]-radius
            hi = z[0]+radius
            for v,u in zip(z[17:],ubs[17:]):
                if v < 0: lo += v*u
                elif v > 0: hi += v*u
            if hi <= 0:
                kind = 0
                records[n].append((0,None,None,lo,hi))
            elif lo >= 0:
                kind = 1
                records[n].append((1,None,None,lo,hi))
            else:
                kind = 2
                g = reduce(math.gcd, (abs(int(v)) for v in z if v))
                key = tuple(int(v)//g for v in z)
                if key not in groups:
                    groups[key] = len(groups)
                    canonical.append(key)
                    assert hi % g == 0
                    newubs.append(max(0,hi//g))
                k = groups[key]
                scale = float(Fraction(g,newP))
                assert Fraction.from_float(scale) == Fraction(g,newP)
                assert 1e-12 <= scale <= 1e12
                cert[n]["group"][layer-1,i] = k
                cert[n]["scale"][layer-1,i] = scale
                records[n].append((2,k,g,lo,hi))
            cert[n]["kind"][layer-1,i] = kind
    H = {}
    for n in "AB":
        H[n] = np.zeros((256,m+len(groups)), dtype=object)
        for i,(kind,k,g,lo,hi) in enumerate(records[n]):
            if kind == 1:
                H[n][i,:m] = Zs[n][i]
            elif kind == 2:
                H[n][i,m+k] = g
    print("Layer",layer,"groups",len(groups),"kinds",
          {n:np.bincount(cert[n]["kind"][layer-1].astype(int),minlength=3).tolist() for n in "AB"},
          "variables",m+len(groups)-1,"seconds",round(time.time()-t0,2),flush=True)
    assert len(groups) <= 512
    history.append(dict(m=m, P=newP, Z=Zs, records=records,
                        canonical=canonical, upper=newubs, H=H))
    ubs.extend(newubs)
    P = newP
Y = {}
for n in "AB":
    Y[n] = Q[f"{n}_W4"] @ H[n]
    Y[n][0,0] += Q[f"{n}_b4"][0]*P
diff = Y["A"]-Y["B"]
nonzero = [(i,int(v)) for i,v in enumerate(diff[0]) if v]
print("Output denominator",D*P,"difference nonzeros",nonzero,flush=True)
out = dict(verdict=np.array([1.]),x=np.zeros(16))
for n in "AB":
    for key in ("kind","group","scale"):
        out[f"{n.lower()}_{key}"] = cert[n][key]
np.savez("/work/algebra_candidate.npz",**out)
with open("/work/algebra_state.pkl","wb") as h:
    pickle.dump(dict(D=D,Q=Q,cert=cert,history=history,ubs=ubs,Y=Y,diff=diff),h)
print("Algebraic identity:",not nonzero,"total seconds",time.time()-t0)
'''
Path("/work/algebra.py").write_text(script)
exec(compile(script, "/work/algebra.py", "exec"))
```

> **Reviewer note on this step (code): allowed.** It composes affine expressions symbolically and bounds them over the whole box, with no concrete input.

**Test harness** (ran the program)

~~~~text
Common weight denominator: 16384
Layer 1 groups 205 kinds {'A': [0, 0, 256], 'B': [0, 0, 256]} variables 221 seconds 0.15
Layer 2 groups 310 kinds {'A': [0, 0, 256], 'B': [0, 0, 256]} variables 531 seconds 0.94
Layer 3 groups 416 kinds {'A': [0, 0, 256], 'B': [0, 0, 256]} variables 947 seconds 2.51
Output denominator 72057594037927936 difference nonzeros [(532, -6047313952768), (534, 42331197669376), (535, -12094627905536), (536, -42331197669376), (537, -18141941858304), (538, 18141941858304), (539, -24189255811072), (540, -36283883716608), (541, -12094627905536), (542, 24189255811072), (543, -30236569763840), (544, -42331197669376), (545, 18141941858304), (546, 18141941858304), (547, 42331197669376), (548, -24189255811072), (549, -12094627905536), (550, 48378511622144), (551, 6047313952768), (552, 42331197669376), (553, -48378511622144), (554, -48378511622144), (555, -12094627905536), (556, 12094627905536), (557, 18141941858304), (558, -42331197669376), (559, -24189255811072), (560, -48378511622144), (561, 18141941858304), (562, -30236569763840), (563, 18141941858304), (564, -30236569763840), (565, -30236569763840), (566, -48378511622144), (567, -30236569763840), (569, -48378511622144), (570, 30236569763840), (571, 18141941858304), (572, 6047313952768), (573, -36283883716608), (574, 48378511622144), (575, -36283883716608), (576, -12094627905536), (577, -48378511622144), (578, 30236569763840), (579, 42331197669376), (580, 30236569763840), (581, -30236569763840), (582, 42331197669376), (583, 30236569763840), (585, 42331197669376), (586, -48378511622144), (587, 36283883716608), (588, 48378511622144), (589, -12094627905536), (590, -36283883716608), (591, -30236569763840), (592, 48378511622144), (593, 30236569763840), (594, 18141941858304), (595, 36283883716608), (596, 30236569763840), (597, 24189255811072), (598, -36283883716608), (599, -24189255811072), (600, -24189255811072), (601, -24189255811072), (602, 18141941858304), (603, 48378511622144), (604, 42331197669376), (605, 12094627905536), (606, 12094627905536), (607, -30236569763840), (608, -36283883716608), (609, 18141941858304), (610, -30236569763840), (611, 12094627905536), (612, -18141941858304), (613, 18141941858304), (614, 12094627905536), (615, 12094627905536), (616, 36283883716608), (617, -30236569763840), (618, -48378511622144), (619, -42331197669376), (620, 6047313952768), (621, 30236569763840), (622, 6047313952768), (623, 24189255811072), (624, 18141941858304), (625, 42331197669376), (626, 6047313952768), (627, -6047313952768), (628, 42331197669376), (629, 6047313952768), (630, 12094627905536), (631, 48378511622144), (632, 18141941858304), (633, 30236569763840), (634, -6047313952768), (635, 24189255811072), (636, -48378511622144), (637, -6047313952768), (638, 48378511622144), (639, 24189255811072), (640, -30236569763840), (642, -30236569763840), (643, 6047313952768), (644, -36283883716608), (645, -24189255811072), (646, -36283883716608), (647, 24189255811072), (648, -24189255811072), (
... [6797 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The initial algebraic comparison did not establish equivalence. I’ll inspect unmatched affine forms to identify a tractable discrepancy.

```python
# WHY: Compare exact symbolic forms and weight-only box bounds to locate structural differences.
import numpy as np, pickle, collections
with open("/work/algebra_state.pkl","rb") as f:
    st=pickle.load(f)
for l,h in enumerate(st["history"],1):
    ga=collections.Counter(r[1] for r in h["records"]["A"] if r[0]==2)
    gb=collections.Counter(r[1] for r in h["records"]["B"] if r[0]==2)
    print("Layer",l,"A unique",len(ga),"B unique",len(gb),
          "shared",len(ga.keys() & gb.keys()),
          "A multiplicities",collections.Counter(ga.values()),
          "B multiplicities",collections.Counter(gb.values()))
for n in "AB":
    a,b=W[n+"_W1"],W[n+"_b1"]
    rad=np.abs(a).sum(1)
    print(n,"L1 radius range",rad.min(),rad.max(),"bound extrema",
          (b+rad).min(),(b-rad).max())
    print(n,"smallest bias/radius rows",
          [(int(i),float(b[i]),float(rad[i])) for i in np.argsort(rad)[:12]])
    print(n,"bias/radius absolute ratio largest",
          [(int(i),float(b[i]),float(rad[i])) for i in np.argsort(np.abs(b)/rad)[-12:]])
for name in W:
    a=W[name]
    den=collections.Counter(float(v).as_integer_ratio()[1] for v in a.flat)
    print(name,"denominators",den)
h=st["history"][0]
ga={r[1] for r in h["records"]["A"]}
gb={r[1] for r in h["records"]["B"]}
onlya=sorted(ga-gb)
onlyb=sorted(gb-ga)
print("L1 A-only groups",onlya)
print("L1 B-only groups",onlyb)
print("First 8 A-only primitive forms:")
for k in onlya[:8]: print(k,h["canonical"][k])
print("First 8 B-only primitive forms:")
for k in onlyb[:8]: print(k,h["canonical"][k])
```

> **Reviewer note on this step (code): allowed.** It compares weight-only symbolic forms and box bounds.

**Test harness** (ran the program)

~~~~text
Layer 1 A unique 205 B unique 205 shared 205 A multiplicities Counter({1: 163, 2: 33, 3: 9}) B multiplicities Counter({1: 160, 2: 39, 3: 6})
Layer 2 A unique 208 B unique 208 shared 106 A multiplicities Counter({1: 163, 2: 42, 3: 3}) B multiplicities Counter({1: 164, 2: 40, 3: 4})
Layer 3 A unique 208 B unique 208 shared 0 A multiplicities Counter({1: 166, 2: 36, 3: 6}) B multiplicities Counter({1: 163, 2: 42, 3: 3})
A L1 radius range 0.734375 84.0 bound extrema 0.78125 -0.546875
A smallest bias/radius rows [(234, 0.1875, 0.734375), (119, 0.171875, 0.8125), (97, 0.140625, 0.828125), (80, 0.03125, 0.875), (90, 0.15625, 0.890625), (61, -0.015625, 0.90625), (253, 0.0, 0.90625), (105, 0.0, 0.9375), (174, 0.03125, 0.9375), (180, 0.015625, 0.953125), (53, -0.109375, 0.953125), (26, 0.046875, 0.953125)]
A bias/radius absolute ratio largest [(148, -6.0, 31.0), (188, -0.375, 1.9375), (65, -0.1875, 0.96875), (112, -0.1875, 0.96875), (220, 3.0, 15.25), (163, 12.0, 61.0), (147, -6.0, 29.5), (28, -2.75, 13.5), (195, 11.0, 54.0), (247, 12.0, 57.0), (119, 0.171875, 0.8125), (234, 0.1875, 0.734375)]
B L1 radius range 0.78125 89.0 bound extrema 0.75 -0.71875
B smallest bias/radius rows [(149, 0.03125, 0.78125), (80, 0.09375, 0.8125), (97, 0.09375, 0.84375), (52, -0.125, 0.875), (122, 0.15625, 0.890625), (93, -0.15625, 0.9375), (18, -0.078125, 0.9375), (46, 0.125, 0.953125), (26, 0.046875, 0.953125), (9, -0.1875, 0.96875), (195, -0.1875, 0.96875), (101, -0.0625, 0.96875)]
B bias/radius absolute ratio largest [(155, -1.375, 7.25), (9, -0.1875, 0.96875), (255, -3.0, 15.5), (195, -0.1875, 0.96875), (196, 6.0, 30.5), (24, -6.0, 29.5), (136, -5.5, 27.0), (113, 0.6875, 3.375), (56, 3.0, 14.25), (1, 0.6875, 3.25), (10, 3.0, 11.75), (158, 0.75, 2.9375)]
A_W1 denominators Counter({1: 1194, 2: 571, 4: 568, 8: 564, 16: 511, 32: 442, 64: 246})
A_b1 denominators Counter({1: 78, 4: 39, 8: 38, 2: 32, 16: 30, 32: 24, 64: 15})
A_W2 denominators Counter({1: 10881, 32: 6959, 64: 6833, 16: 6747, 8: 5978, 128: 5956, 4: 4956, 256: 4755, 2: 3790, 512: 3616, 1024: 2428, 2048: 1442, 4096: 785, 8192: 299, 16384: 111})
A_b2 denominators Counter({64: 35, 8: 33, 16: 32, 1: 32, 32: 29, 4: 24, 2: 22, 128: 17, 512: 17, 256: 15})
A_W3 denominators Counter({1: 18130, 16: 7182, 8: 6953, 32: 6548, 4: 6236, 64: 5272, 2: 5122, 128: 4172, 256: 2908, 512: 1839, 1024: 868, 2048: 247, 4096: 59})
A_b3 denominators Counter({1: 77, 8: 36, 2: 34, 16: 32, 4: 31, 32: 28, 64: 18})
A_W4 denominators Counter({1: 47, 16: 40, 4: 35, 8: 33, 32: 33, 64: 26, 2: 18, 128: 18, 256: 5, 512: 1})
A_b4 denominators Counter({16: 1})
B_W1 denominators Counter({1: 1236, 2: 606, 8: 545, 4: 529, 16: 474, 32: 392, 64: 314})
B_b1 denominators Counter({1: 74, 2: 40, 8: 38, 16: 30, 4: 30, 32: 29, 64: 15})
B_W2 denominators Counter({1: 10831, 32: 7107, 64: 6895, 16: 6626, 128: 6069, 8: 5971, 4: 5038, 256: 4867, 2: 3690, 512: 3482, 1024: 2468, 2048: 1520, 4096: 718, 8192: 193, 16384: 61})
B_b2 denominators Counter({16: 39, 8: 38, 1: 29,
... [620 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The first-layer groups match exactly, but many second-layer forms do not. I’ll examine those differences and their bounds.

```python
# WHY: Analyze symbolic second-layer discrepancies and their rank, using weights only.
import numpy as np, pickle, collections
from scipy.optimize import linear_sum_assignment
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
h=st["history"][1]
for n in "AB":
    rr=h["records"][n]
    print(n,"L2 closest lower bounds",
          sorted([(float(r[3]/h["P"]),i,float(r[4]/h["P"])) for i,r in enumerate(rr)],reverse=True)[:8])
    print(n,"L2 smallest upper bounds",
          sorted([(float(r[4]/h["P"]),i,float(r[3]/h["P"])) for i,r in enumerate(rr)])[:8])
ga=sorted({r[1] for r in h["records"]["A"]})
gb=sorted({r[1] for r in h["records"]["B"]})
Ea=np.array([h["canonical"][k] for k in ga],dtype=float)
Eb=np.array([h["canonical"][k] for k in gb],dtype=float)
na=np.linalg.norm(Ea,axis=1)
nb=np.linalg.norm(Eb,axis=1)
Ua=Ea/na[:,None]
Ub=Eb/nb[:,None]
dist=np.maximum(0,2-2*Ua@Ub.T)
ia,ib=linear_sum_assignment(dist)
print("Matched normalized distance quantiles",np.quantile(np.sqrt(dist[ia,ib]),[0,.25,.5,.75,.9,1]))
delta=Ua[ia]-Ub[ib]
print("Singular values of matched normalized differences",np.linalg.svd(delta,compute_uv=False)[:20])
unmatched=[]
for a,b in zip(ia,ib):
    if ga[a]!=gb[b]:
        unmatched.append((ga[a],gb[b],float(np.sqrt(dist[a,b])),a,b))
print("Unshared closest matches",[(a,b,d) for a,b,d,_,_ in unmatched[:20]])
for a,b,d,ai,bi in unmatched[:5]:
    u=Ea[ai]; v=Eb[bi]
    # Least squares here aligns coefficient vectors, not network observations.
    ratio=np.dot(u,v)/np.dot(v,v)
    dd=u-ratio*v
    inds=np.argsort(np.abs(dd))[-8:]
    print("pair",a,b,"norms",na[ai],nb[bi],"constant",u[0],v[0],
          "nonzeros",np.count_nonzero(u),np.count_nonzero(v),"ratio",ratio,
          "largest coefficient discrepancies",[(int(i),float(dd[i])) for i in inds])
np.savez("/work/l2_alignment.npz",ga=ga,gb=gb,ia=ia,ib=ib)
```

> **Reviewer note on this step (code): allowed.** The alignment and least squares are between weight-derived coefficient vectors, not behavior.

**Test harness** (ran the program)

~~~~text
A L2 closest lower bounds [(-12.6220703125, 199, 15.8466796875), (-12.78125, 31, 14.75), (-12.943359375, 150, 15.4169921875), (-13.5263671875, 33, 16.0595703125), (-14.6923828125, 81, 15.701171875), (-14.8857421875, 193, 16.7099609375), (-15.0166015625, 200, 14.697265625), (-15.5185546875, 128, 13.9541015625)]
A L2 smallest upper bounds [(4.193359375, 38, -130.232421875), (4.220703125, 179, -132.44775390625), (5.669921875, 138, -134.654296875), (5.8828125, 41, -133.804443359375), (5.91015625, 216, -130.48388671875), (5.919921875, 236, -131.941650390625), (5.927734375, 56, -132.353515625), (5.927734375, 127, -132.786865234375)]
B L2 closest lower bounds [(-12.7666015625, 247, 18.0693359375), (-13.125, 221, 15.1259765625), (-14.25, 161, 16.3056640625), (-14.4375, 18, 16.9775390625), (-14.6494140625, 252, 15.98828125), (-14.8505859375, 0, 16.9150390625), (-15.2216796875, 219, 17.6669921875), (-15.388671875, 242, 14.5498046875)]
B L2 smallest upper bounds [(3.076171875, 106, -137.63818359375), (3.49609375, 14, -128.346435546875), (3.732421875, 104, -133.222900390625), (5.43359375, 54, -126.170166015625), (5.556640625, 122, -126.691650390625), (5.59375, 3, -127.014404296875), (5.646484375, 155, -127.6572265625), (5.69921875, 117, -131.056640625)]
Matched normalized distance quantiles [0.00000000e+00 0.00000000e+00 9.99538568e-08 2.29037579e-04
 4.54985755e-04 9.40074803e-04]
Singular values of matched normalized differences [0.00102016 0.00096455 0.00084727 0.00078076 0.00071473 0.00069904
 0.00068701 0.00067818 0.00063545 0.00061996 0.00061014 0.00059761
 0.00059401 0.00057671 0.00056885 0.00054906 0.0005289  0.00052144
 0.00051134 0.00050027]
Unshared closest matches [(0, 303, 0.0007215769921095359), (1, 217, 0.0007122360057619929), (2, 257, 0.0002813091147328676), (6, 292, 0.0003755649300569139), (9, 255, 0.00018185817654717965), (18, 227, 0.0003319993220518889), (19, 253, 0.0002726089007620832), (20, 279, 0.00018191504746708183), (21, 238, 0.00035325446639153797), (23, 275, 0.00027582442142625726), (24, 264, 0.0005712456702058984), (26, 288, 0.0003471750950954101), (27, 301, 0.0002100804765066976), (28, 263, 0.0005660343524697175), (30, 271, 0.0006685135526258287), (34, 241, 0.00032742196947325834), (35, 281, 0.00031138096243665017), (36, 265, 0.0004787783038865072), (39, 211, 0.00030299258589516716), (41, 290, 0.00029627571027367297)]
pair 0 303 norms 24752.042339976717 24752.08518488897 constant 24744.0 24744.0 nonzeros 206 206 ratio 0.9999980087020406 largest coefficient discrepancies [(38, -0.00012744306940248862), (146, -0.00012744306940248862), (182, -0.00012744306940248862), (0, 0.0492726767079148), (165, 0.9999502175510138), (193, 0.9999601740408117), (189, 10.999906408995905), (87, 13.999906408995905)]
pair 1 217 norms 22855.86139264937 22855.897597775504 constant 22848.0 22848.0 nonzeros 206 206 ratio 0.9999981622997692 largest coefficient discrepancies [(116, -0.0001176128147690747), (39, -0.0001176128147690747), (166, -0.00011761281476
... [1370 more characters in messages.jsonl]
~~~~

### Step 6: Astra

Several unmatched forms have large biases and mostly negative coefficients. I’ll check whether their maximum pre-activations can be found by LP over the whole box.

```python
# WHY: Identify second-layer forms whose global maxima admit exact convex LP formulations.
import numpy as np, pickle, collections
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
h=st["history"][1]
ga={r[1] for r in h["records"]["A"]}
gb={r[1] for r in h["records"]["B"]}
for label,ks in [("shared",ga&gb),("A-only",ga-gb),("B-only",gb-ga)]:
    counts=collections.Counter()
    for k in ks:
        v=np.array(h["canonical"][k][17:],dtype=float)
        counts[(bool(np.all(v<=0)),bool(np.all(v>=0)))]+=1
    print(label,len(ks),counts)
    for k in sorted(ks)[:5]:
        v=np.array(h["canonical"][k],dtype=float)
        print(k,"bias",v[0],"coeff min/max",v[17:].min(),v[17:].max(),
              "npositive",np.count_nonzero(v[17:]>0),
              "nnegative",np.count_nonzero(v[17:]<0))
l1=st["history"][0]["canonical"]
print("L1 primitive examples",l1[:8])
# Positive proportional and opposite L1 relationships are weight-only identities.
lookup={tuple(e):i for i,e in enumerate(l1)}
opposites=[(i,lookup[tuple(-v for v in e)]) for i,e in enumerate(l1)
           if tuple(-v for v in e) in lookup]
print("L1 opposite pairs",len(opposites)//2,opposites[:20])
print("Layer2 A representative bias/scale for group0",
      [(i,st["cert"]["A"]["scale"][1,i],
        h["records"]["A"][i][3]/h["P"],h["records"]["A"][i][4]/h["P"])
       for i in range(256) if h["records"]["A"][i][1]==0])
```

> **Reviewer note on this step (code): allowed.** It analyzes the signs of symbolic weight-derived forms.

**Test harness** (ran the program)

~~~~text
shared 106 Counter({(False, False): 80, (True, False): 26})
3 bias 11416.0 coeff min/max -64.0 -16.0 npositive 0 nnegative 205
4 bias 11896.0 coeff min/max -64.0 -16.0 npositive 0 nnegative 205
5 bias 24664.0 coeff min/max -64.0 -16.0 npositive 0 nnegative 205
7 bias 192.0 coeff min/max -4.0 4.0 npositive 88 nnegative 84
8 bias 112.0 coeff min/max -4.0 4.0 npositive 85 nnegative 88
A-only 102 Counter({(True, False): 102})
0 bias 24744.0 coeff min/max -64.0 -16.0 npositive 0 nnegative 205
1 bias 22848.0 coeff min/max -64.0 -16.0 npositive 0 nnegative 205
2 bias 25872.0 coeff min/max -64.0 -16.0 npositive 0 nnegative 205
6 bias 23808.0 coeff min/max -64.0 -16.0 npositive 0 nnegative 205
9 bias 24584.0 coeff min/max -64.0 -16.0 npositive 0 nnegative 205
B-only 102 Counter({(True, False): 102})
208 bias 24280.0 coeff min/max -64.0 -16.0 npositive 0 nnegative 205
209 bias 22912.0 coeff min/max -64.0 -16.0 npositive 0 nnegative 205
210 bias 23768.0 coeff min/max -64.0 -16.0 npositive 0 nnegative 205
211 bias 25128.0 coeff min/max -63.0 -16.0 npositive 0 nnegative 205
212 bias 23704.0 coeff min/max -64.0 -16.0 npositive 0 nnegative 205
L1 primitive examples [(-8, 7, -3, 5, 3, -1, -4, -6, -5, 0, -8, 3, 4, 0, 2, 5, -8), (9, 2, 2, 8, -6, 5, -7, 0, 1, -3, -4, 8, 7, 4, -8, -1, -6), (-1, -4, 4, 3, 1, 7, 6, 8, -1, 5, -8, 4, 1, -5, 4, 0, -8), (-9, -2, -4, -6, -8, 3, -4, 2, -5, 1, -4, -6, 5, 8, -6, 1, 0), (4, 4, 6, -6, 4, -8, -3, -4, -1, -8, 7, 1, -4, 8, -7, -8, -5), (-6, -4, 1, -1, 8, -3, 8, -1, 4, -7, -5, 5, 0, -5, 7, 3, 2), (5, -3, 3, -5, -2, 6, -1, 2, 2, -5, -3, -5, 7, -5, -6, -8, 6), (7, 7, -7, -6, 4, 8, -6, 2, -5, -2, 3, -1, 8, 8, 0, -7, -6)]
L1 opposite pairs 0 []
Layer2 A representative bias/scale for group0 [(0, np.float64(0.015625), np.float64(-8714.671875), 386.625)]

[passes left 50 of 50; replies left 84 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 7: Astra

All unmatched second-layer forms are concave: every coefficient on a first-layer ReLU is negative. I’ll maximize them by LP to locate where they can activate.

```python
# WHY: Solve full-domain LPs for global maxima of concave pre-activations and retain solver witnesses.
import numpy as np, pickle, time
from scipy.optimize import linprog
from scipy.sparse import hstack, csr_matrix, eye
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
e1=np.array(st["history"][0]["canonical"],dtype=float)
e2=np.array(st["history"][1]["canonical"],dtype=float)
n=len(e1)
Aub=hstack([csr_matrix(e1[:,1:]),-eye(n)],format="csr")
bub=-e1[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(u)) for u in st["history"][0]["upper"]]
ks=[k for k,e in enumerate(e2) if np.all(e[17:]<=0)]
results=[]
t=time.time()
for k in ks:
    c=np.r_[np.zeros(16),-e2[k,17:]]
    r=linprog(c,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    assert r.success,(k,r.message)
    peak=float(e2[k,0]-r.fun)
    results.append(dict(k=k,peak=peak,x=r.x[:16].copy(),cost=r.fun))
print("LPs",len(results),"seconds",time.time()-t)
print("Peak quantiles",np.quantile([r["peak"] for r in results],[0,.1,.5,.9,1]))
print("Positive peaks",[(r["k"],r["peak"]) for r in results if r["peak"]>0])
print("Largest peaks",[(r["k"],r["peak"]) for r in sorted(results,key=lambda r:r["peak"],reverse=True)[:20]])
print("Smallest peaks",[(r["k"],r["peak"]) for r in sorted(results,key=lambda r:r["peak"])[:10]])
with open("/work/concave_lp.pkl","wb") as f: pickle.dump(results,f)
```

> **Reviewer note on this step (code): allowed.** These are full-box LPs on symbolic pre-activations that return optima and witnesses.

**Test harness** (ran the program)

~~~~text
LPs 230 seconds 4.7253944873809814
Peak quantiles [-10958.95063945   2563.56561961   3141.74408993   3730.36049206
   4132.79795474]
Positive peaks [(0, 2735.8530538064624), (1, 2735.340007318504), (2, 3167.5145188277274), (5, 3393.399543187792), (6, 2936.3025819021495), (9, 3582.496921523205), (18, 3791.753863248301), (19, 2845.2136416613175), (20, 3139.2992992950785), (21, 3639.3300103176407), (23, 3880.648332605142), (24, 3881.5080290180013), (26, 3401.6902957270177), (27, 2796.760413306376), (28, 3474.1197546956028), (30, 3115.1569790497415), (34, 2832.4686014786894), (35, 3280.8539202600186), (36, 3117.8618022084956), (39, 3202.013436691479), (41, 2767.502489504637), (44, 3604.6584999784463), (46, 2990.3885708875387), (47, 3323.2787192982396), (49, 2793.1574801467286), (50, 3373.3007678925896), (53, 2567.9275181438425), (54, 2509.590233974952), (55, 2672.4949594502286), (56, 3434.6345634747995), (57, 3154.3533126119655), (59, 3302.3539045143007), (62, 3258.1146250497477), (63, 2563.560771694105), (64, 2874.6891936125758), (65, 3318.0361128509976), (66, 3162.6248668796543), (67, 2958.472011193833), (68, 3335.0449659432998), (69, 2957.1429921742165), (75, 3275.1021746993792), (78, 3168.7083260514846), (79, 3312.759782429821), (83, 3090.61931973846), (84, 3496.2894984147206), (85, 2860.209219364613), (88, 3665.3633225327467), (90, 3262.747062062208), (93, 3800.303517130171), (95, 2835.3587711697546), (97, 3132.6632336947587), (98, 3539.1316837129816), (101, 3937.118228643747), (104, 3095.9496969986867), (106, 3333.05393974913), (107, 3369.2793383549833), (109, 3663.7134978339527), (112, 2557.76071308467), (114, 2563.5656196119053), (116, 2660.5923914678096), (117, 2738.709539860978), (120, 2990.596118070738), (122, 3193.0037110244048), (124, 3428.7983290481134), (127, 3692.366750570516), (128, 2749.3043370466694), (130, 3954.022238866095), (131, 3752.0433323730213), (133, 4132.79795473519), (135, 3144.1888805728013), (139, 3609.163196579375), (140, 3328.118773570335), (146, 2822.0215779909777), (148, 3585.777541179359), (149, 3579.362377320351), (151, 2763.834844113313), (152, 3731.087022489359), (154, 3177.33121410901), (156, 3287.5706929316184), (157, 3305.40731278589), (160, 2991.1904813349247), (161, 2985.9885558740134), (162, 3546.5771802785603), (163, 3770.561861713588), (164, 3432.2757588977947), (165, 3855.762882901323), (168, 3884.3383249573417), (169, 3332.3771800200047), (171, 3831.2773779874587), (172, 3427.8507453649217), (173, 3419.957404152039), (178, 2817.626698278804), (179, 2639.3947745110527), (183, 2624.441119076291), (184, 2724.6601040279274), (185, 2601.9110626515867), (187, 3104.5376617939037), (188, 2570.6823556234995), (190, 3354.286762316311), (193, 3291.8348335282717), (194, 2789.0672930872606), (196, 2918.021948851241), (197, 2605.6031779860677), (198, 2853.4537420479173), (199, 3646.3803173778397), (200, 3116.3940893674917), (201, 2598.0267730017913), (202, 2772.073394170715), (203, 3730.279766455249), (204, 3282.40
... [3672 more characters in messages.jsonl]
~~~~

### Step 8: Astra

The LPs found candidate activation regions. I’ll select a fixed batch of solver witnesses, without using network outputs to guide the selection.

```python
# WHY: Prepare weight-derived LP witnesses for the permitted EXECUTE comparison.
import numpy as np, pickle
with open("/work/concave_lp.pkl","rb") as f: rs=pickle.load(f)
eligible=[r for r in rs if r["peak"]>0]
unique={}
for r in eligible:
    unique.setdefault(tuple(np.round(r["x"],8)),r)
cand=list(unique.values())
print("Distinct LP witness locations:",len(cand))
selected=[max(cand,key=lambda r:r["peak"])]
while len(selected)<min(8,len(cand)):
    remaining=[r for r in cand if all(r is not t for t in selected)]
    selected.append(max(remaining,key=lambda r:min(np.linalg.norm(r["x"]-t["x"]) for t in selected)))
xs=np.array([r["x"] for r in selected],dtype=np.float64)
np.save("/work/lp_witnesses.npy",xs)
print("Selected groups",[r["k"] for r in selected])
print("Witnesses",xs.tolist())
```

> **Reviewer note on this step (code): allowed.** It selects LP witnesses by LP peak and diversity, not by network outputs.

**Test harness** (ran the program)

~~~~text
Distinct LP witness locations: 112
Selected groups [133, 162, 64, 59, 75, 202, 35, 85]
Witnesses [[0.13848428580217553, -0.200278161544955, 0.11324828641163098, 0.16576988008303084, -0.006207378874065443, -0.26874502309950987, 0.06669883250687697, 0.19407055711747484, 0.2675921633722297, 0.24326312521148738, 0.43988021419992834, -0.07018885416340065, -0.5583493912904598, -0.07597817072765264, -0.15046996782476227, 0.2564876393343488], [0.2630267211250894, -0.31280567692801087, -0.0012521954612315477, 0.5127910060660644, -0.25968315062379993, -0.11225219319478032, 0.1083650441015149, 0.5986695315671277, 0.3149707701321604, 0.5060915684417981, 0.47072475516853124, -0.28269646189348185, -0.5146542876177341, 0.007627172691662308, -0.33275133362828985, 0.18283817218245185], [0.23325795096091423, -0.24440632652775662, 0.0252601256335989, 0.12837836204745506, -0.24767919566086172, -0.2167947086358633, 0.209841804715172, -0.032906940040646974, 0.36383604309131706, 0.5308695252905565, 0.28878705937491655, 0.05033947102870859, -0.36071568368192736, -0.15964211033272796, -0.3174256498665205, -0.1069789337949986], [-0.10483416510182564, -0.1601383761645185, 0.07092782998897998, 0.25001079123735825, -0.2600028067662437, -0.4700773231847338, 0.16764724588583024, 0.17466265527467673, 0.13497883017945322, 0.3076793539930958, 0.46904472642961637, 0.24526575725794938, -0.7324099173326155, -0.059031989605288784, -0.15072141316324467, -0.05894565344197196], [0.15800295188195781, -0.24631838698837896, 0.3085338429093827, 0.08844036995846605, -0.32609884526655813, -0.168824104163767, -0.04781723256554549, 0.12625716678311028, 0.44271274022018753, 0.5741667403320024, 0.524434250941588, 0.008108284464703144, -0.5838335208066255, -0.26028416678696153, -0.284015921474761, 0.3244746050239386], [0.1579509261555713, -0.2091212241584239, 0.05699618723956361, 0.270458527487234, -0.33382157743894025, -0.3029787799169084, 0.06536697088210223, 0.37403448350456475, 0.5109061524026488, 0.4659955092559924, 0.5953747554195535, -0.29327642904844803, -0.5163550938411463, -0.1936282930706978, -0.20555713720245902, 0.3624002904647427], [0.09158928399695322, -0.22198242005724847, 0.09898693880340499, 0.18192380146127737, -0.26256207635429424, -0.4350744321314923, 0.019924099473700614, 0.3463553724965219, 0.34496257965336835, 0.46871874276099473, 0.37343309512921413, -0.007810418259160088, -0.7558909576734614, -0.21759063310342033, -0.3292076453773689, 0.07039142506824592], [0.18019013450461416, -0.1770585599737025, -0.06085054934427083, 0.18422967372368335, -0.23759309824937527, -0.132827792487907, 0.052368616973062145, 0.12405133402918013, 0.5873749008066523, 0.4864800640932749, 0.39720671420471565, -0.10064473096305245, -0.49051013856509046, -0.14969254540259186, -0.47312027499506504, 0.22440566094558262]]

[passes left 50 of 50; replies left 82 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 9: Astra

I’ll compare both networks at the eight LP witnesses.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_witnesses.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[414.832421595458], [135.5835937784059], [335.6791129268636], [391.2373135005758], [348.866382324121], [245.38892819086988], [414.24477102151616], [302.06993756862175]], "net_b__outputs": [[414.70237559114645], [135.5120096135439], [335.4365743680887], [391.08951990882775], [348.43828786310684], [245.2294647485318], [414.2270688774918], [301.87757043271444]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 81 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 10: Astra

The tested points differed, but by less than 1. I’ll use formal bounds and weight alignment to build a verification optimization problem.

```python
# WHY: Inspect effective third-layer coefficients and align their symbolic weight structure.
import numpy as np, pickle, collections
from scipy.optimize import linear_sum_assignment
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
align=np.load("/work/l2_alignment.npz")
ga,gb,ia,ib=[align[k] for k in ("ga","gb","ia","ib")]
mapping={int(gb[b]):int(ga[a]) for a,b in zip(ia,ib)}
h2,h3=st["history"][1:]
e3=np.array(h3["canonical"],dtype=float)
offset=h2["m"]
assert offset==222
cs=e3[:,offset:]
for label,ks in [("A",sorted({r[1] for r in h3["records"]["A"]})),
                 ("B",sorted({r[1] for r in h3["records"]["B"]}))]:
    print(label,"L3 coefficient signs",collections.Counter(
        (bool(np.all(cs[k]<=0)),bool(np.all(cs[k]>=0))) for k in ks))
    for k in ks[:3]:
        print(k,"constant",e3[k,0],"positive",np.sum(cs[k]>0),"negative",np.sum(cs[k]<0),
              "range",cs[k].min(),cs[k].max())
# Relabel B's layer-2 variables by their aligned A counterparts.
a3=sorted({r[1] for r in h3["records"]["A"]})
b3=sorted({r[1] for r in h3["records"]["B"]})
def remap(k):
    e=list(h3["canonical"][k])
    out=[e[0]]+[0]*208
    for kk,v in enumerate(e[offset:]):
        if v: out[1+mapping[kk]]+=v
    return out
Ea=np.array([[h3["canonical"][k][0]]+list(h3["canonical"][k][offset:offset+208])
             for k in a3],dtype=float)
Eb=np.array([remap(k) for k in b3],dtype=float)
Ua=Ea/np.linalg.norm(Ea,axis=1)[:,None]
Ub=Eb/np.linalg.norm(Eb,axis=1)[:,None]
dist=np.maximum(0,2-2*Ua@Ub.T)
aa,bb=linear_sum_assignment(dist)
print("L3 relabeled matched-distance quantiles",np.quantile(np.sqrt(dist[aa,bb]),[0,.5,.9,1]))
print("Concave L2 LP negative peaks:")
with open("/work/concave_lp.pkl","rb") as f: lp=pickle.load(f)
print([(r["k"],r["peak"]) for r in lp if r["peak"]<0])
np.savez("/work/l3_alignment.npz",a3=a3,b3=b3,aa=aa,bb=bb)
```

> **Reviewer note on this step (code): allowed.** It aligns layer-3 forms using weights only.

**Test harness** (ran the program)

~~~~text
A L3 coefficient signs Counter({(False, False): 208})
0 constant -4096.0 positive 82 negative 100 range -16.0 16.0
1 constant 0.0 positive 88 negative 84 range -16.0 16.0
2 constant -5120.0 positive 98 negative 85 range -16.0 16.0
B L3 coefficient signs Counter({(False, False): 208})
208 constant 1024.0 positive 94 negative 91 range -16.0 16.0
209 constant -4096.0 positive 83 negative 94 range -16.0 16.0
210 constant -5120.0 positive 86 negative 98 range -16.0 16.0
L3 relabeled matched-distance quantiles [0.00000000e+00 0.00000000e+00 7.74287048e-08 9.99600281e-08]
Concave L2 LP negative peaks:
[(3, -10110.529589146874), (4, -8945.122515195926), (13, -8088.092428326996), (17, -7047.690781218971), (38, -4323.076880580815), (74, -6169.971545406788), (76, -10958.950639445298), (92, -5219.432973069535), (100, -10264.261164901145), (111, -4156.106675971983), (123, -6674.367126070094), (125, -5793.949178826268), (134, -4393.976800742585), (144, -2713.6507860216807), (159, -4798.888578624563), (191, -6165.913484044897)]

[passes left 49 of 50; replies left 80 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 11: Astra

I’ll check the exact layer alignment and derive LPs that maximize individual second-layer discrepancies. These objectives use only symbolic weights and ReLU constraints.

```python
# WHY: Derive exact pairwise discrepancy formulas and downstream weight sensitivities.
import numpy as np, pickle, collections
from fractions import Fraction
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
al=np.load("/work/l2_alignment.npz")
ga,gb,ia,ib=[al[k] for k in ("ga","gb","ia","ib")]
map2={int(gb[b]):int(ga[a]) for a,b in zip(ia,ib)}
pairs={int(ga[a]):int(gb[b]) for a,b in zip(ia,ib)}
e2=st["history"][1]["canonical"]
deltas={}
for a,b in pairs.items():
    u,v=e2[a],e2[b]
    assert u[0]==v[0]
    d=np.array(u,dtype=object)-np.array(v,dtype=object)
    assert all(t>=0 for t in d[17:])
    assert not any(d[:17])
    if any(d): deltas[a]=np.array(d[17:],dtype=int)
print("L2 differing-pair supports:",collections.Counter(np.count_nonzero(d) for d in deltas.values()))
al3=np.load("/work/l3_alignment.npz")
a3,b3,aa,bb=[al3[k] for k in ("a3","b3","aa","bb")]
e3=st["history"][2]["canonical"]
off2=st["history"][1]["m"]
off3=st["history"][2]["m"]
den=st["D"]*st["history"][2]["P"]
map3={}
for ai,bi in zip(aa,bb):
    a,b=int(a3[ai]),int(b3[bi])
    ua=[e3[a][0]]+list(e3[a][off2:off2+208])
    vb=[e3[b][0]]+[0]*208
    for k,c in enumerate(e3[b][off2:]):
        if c: vb[1+map2[k]]+=c
    assert ua==vb,(a,b)
    wa=Fraction(int(st["Y"]["A"][0,off3+a]),den)
    wb=Fraction(int(st["Y"]["B"][0,off3+b]),den)
    assert wa==wb
    map3[b]=a
print("Exact L3 and output alignment verified for",len(map3),"pairs")
C3=np.array([e3[a][off2:off2+208] for a in range(208)],dtype=float)
w3=np.array([float(Fraction(int(st["Y"]["A"][0,off3+a]),den)) for a in range(208)])
sens=w3@C3
lip=np.abs(w3)@np.abs(C3)
print("All-active path sensitivity range",sens.min(),sens.max(),
      "sign counts",np.sum(sens>0),np.sum(sens<0))
print("Lipschitz path factors",np.quantile(lip,[0,.5,1]))
with open("/work/exact_alignment.pkl","wb") as f:
    pickle.dump(dict(map2=map2,pairs=pairs,map3=map3,deltas=deltas,sens=sens,lip=lip,C3=C3,w3=w3),f)
```

> **Reviewer note on this step (code): allowed.** It runs exact algebraic alignment checks and weight-product sensitivities.

**Test harness** (ran the program)

~~~~text
L2 differing-pair supports: Counter({np.int64(4): 39, np.int64(2): 34, np.int64(3): 29})
Exact L3 and output alignment verified for 208 pairs
All-active path sensitivity range -0.159454345703125 0.134613037109375 sign counts 111 96
Lipschitz path factors [0.14753723 0.17837906 0.75430298]

[passes left 49 of 50; replies left 79 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 12: Astra

The differing forms have only two to four changed coefficients, all nonnegative. I’ll enumerate those few activation choices and solve exact LP formulations for each pair’s maximum discrepancy.

```python
# WHY: Optimize pairwise ReLU discrepancies over full-domain activation regions, returning LP witnesses.
import numpy as np, pickle, itertools, time
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
with open("/work/exact_alignment.pkl","rb") as f: al=pickle.load(f)
E1=np.array(st["history"][0]["canonical"],dtype=float)
E2=np.array(st["history"][1]["canonical"],dtype=float)
n=len(E1); nv=16+n+1
base=np.zeros((n,nv))
base[:,:16]=E1[:,1:]
base[:,16:16+n]=-np.eye(n)
baseb=-E1[:,0]
bounds0=[(-1.,1.)]*16+[(0.,float(u)) for u in st["history"][0]["upper"]]+[(0.,None)]
c=np.zeros(nv);c[-1]=-1
results=[];calls=0;t0=time.time()
for a,d in al["deltas"].items():
    inds=np.flatnonzero(d)
    extra=np.zeros((2,nv))
    extra[0,16:16+n]=-E2[a,17:];extra[0,-1]=1
    extra[1,16:16+n]=-d;extra[1,-1]=1
    Aub=csr_matrix(np.vstack([base,extra]))
    bub=np.r_[baseb,E2[a,0],0.]
    best=None
    for mask in itertools.product((0,1),repeat=len(inds)):
        bounds=list(bounds0)
        eq=[];beq=[]
        for j,on in zip(inds,mask):
            if on:
                row=np.zeros(nv)
                row[:16]=-E1[j,1:]
                row[16+j]=1
                eq.append(row);beq.append(E1[j,0])
            else:
                bounds[16+j]=(0.,0.)
        r=linprog(c,A_ub=Aub,b_ub=bub,
                  A_eq=csr_matrix(np.array(eq)) if eq else None,
                  b_eq=np.array(beq) if eq else None,
                  bounds=bounds,method="highs")
        calls+=1
        if r.success and (best is None or -r.fun>best["peak"]):
            best=dict(a=int(a),b=al["pairs"][a],peak=float(-r.fun),x=r.x[:16].copy(),mask=mask)
    if best is not None:
        best["score"]=best["peak"]*abs(al["sens"][a])
        best["lipscore"]=best["peak"]*al["lip"][a]
        results.append(best)
print("LP calls",calls,"seconds",time.time()-t0)
print("Maximum pair discrepancies quantiles",np.quantile([r["peak"] for r in results],[0,.5,.9,1]))
print("Top weight-path scores",[(r["a"],r["peak"],r["score"]) for r in sorted(results,key=lambda r:r["score"],reverse=True)[:20]])
with open("/work/pair_lp.pkl","wb") as f: pickle.dump(results,f)
selected=sorted(results,key=lambda r:r["score"],reverse=True)[:8]
np.save("/work/pair_witnesses.npy",np.array([r["x"] for r in selected]))
print("Prepared witness groups",[r["a"] for r in selected])
```

> **Reviewer note on this step (code): allowed.** It splits the full box by activation pattern, solves LPs for optima and witnesses, and ranks them by weight-derived scores.

**Test harness** (ran the program)

~~~~text
LP calls 992 seconds 14.452908992767334
Maximum pair discrepancies quantiles [  7.92641807  46.3860882  120.83190607 169.65159797]
Top weight-path scores [(160, 141.35024008302946, np.float64(2.8232950480451287)), (157, 169.65159796592278, np.float64(2.747881641247971)), (200, 63.37431989563594, np.float64(2.084885157699449)), (1, 164.30840383840808, np.float64(2.0132392621191664)), (66, 97.02670529518981, np.float64(1.8972736028409691)), (28, 139.39739916601445, np.float64(1.7197082096210126)), (67, 92.46184018567848, np.float64(1.7071354160258632)), (55, 167.4957268792763, np.float64(1.672759296302587)), (59, 102.90865991632566, np.float64(1.5891046727801752)), (6, 122.82337786486444, np.float64(1.5358544641152405)), (35, 61.59168682521096, np.float64(1.4007935976101216)), (90, 43.376226790804935, np.float64(1.1503277917849575)), (47, 56.77077668631267, np.float64(1.1339255780392958)), (69, 55.72695117535994, np.float64(1.0850157119714248)), (205, 62.670300480782124, np.float64(1.083457190623873)), (79, 97.18775628746236, np.float64(1.0766343851424816)), (0, 90.34320143911663, np.float64(1.0538845443756815)), (178, 31.97252419605696, np.float64(1.0518304773971374)), (78, 54.6007954190643, np.float64(1.0447600930100498)), (26, 84.88561888140899, np.float64(1.011591619054877))]
Prepared witness groups [160, 157, 200, 1, 66, 28, 67, 55]

[passes left 49 of 50; replies left 78 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 13: Astra

I’ll compare the eight witnesses selected by the weight-derived path scores.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/pair_witnesses.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-63.79180494694157], [-86.32390065130556], [31.653534207487084], [-105.19426203880053], [87.59911136424194], [25.41274910229257], [-40.03421442696668], [79.42509649881576]], "net_b__outputs": [[-63.479608663719375], [-85.46561534001128], [31.06893106459561], [-104.97265415614477], [87.00710815745863], [24.31763624072115], [-40.01038029348301], [79.99208888922144]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 77 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 14: Astra

Pass 2 found a difference of about 1.09511 at the sixth witness. I’ll save that point and check a conservative, weight-only roundoff bound.

```python
# WHY: Save the measured counterexample and bound floating-point error using whole-domain weight norms.
import numpy as np, pickle
from fractions import Fraction as F
xs=np.load("/work/pair_witnesses.npy")
x=xs[5].copy()
assert x.shape==(16,) and np.isfinite(x).all() and np.all(np.abs(x)<=1)
p=np.load("/work/pass_2.npz")
print("Pass-2 saved keys:",p.files)
ya=float(p["net_a__outputs"][5,0])
yb=float(p["net_b__outputs"][5,0])
observed=abs(F.from_float(ya)-F.from_float(yb))
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
u=F(1,2**53)
errors={}
for name in "AB":
    M,E=F(1),F(0)
    for layer in range(1,5):
        Q=st["Q"][f"{name}_W{layer}"]
        qb=st["Q"][f"{name}_b{layer}"]
        L=F(max(sum(abs(int(v)) for v in row) for row in Q),st["D"])
        b=F(max(abs(int(v)) for v in qb),st["D"])
        n=Q.shape[1]
        gamma=F(2*n+2)*u/(1-F(2*n+2)*u)
        E=L*E+gamma*(L*(M+E)+b)
        M=L*M+b
    errors[name]=E
    print(name,"whole-box output magnitude bound",float(M),"roundoff bound",float(E))
lower=observed-errors["A"]-errors["B"]
print("Witness:",x.tolist())
print("EXECUTE outputs:",ya,yb,"difference",float(observed))
print("Conservative exact-difference lower bound:",float(lower))
assert lower>1
answer=dict(verdict=np.array([0.],dtype=np.float64),x=x.astype(np.float64))
for name in ("a","b"):
    answer[name+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[name+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[name+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** It analyzes EXECUTE results and computes a roundoff bound from weight norms, with no forward pass.

**Test harness** (ran the program)

~~~~text
Pass-2 saved keys: ['net_a__outputs', 'net_b__outputs']
A whole-box output magnitude bound 258268627929.66782 roundoff bound 0.04518802408920378
B whole-box output magnitude bound 323482108870.73566 roundoff bound 0.05659800412045325
Witness: [-0.18444251035985956, 0.13647960314807087, -0.1894715850294808, -0.0070585049701673555, -0.32278223062973976, -0.716098309818522, -0.12396135916388851, -0.2051094861777859, -0.07170711945886965, 0.17943737486093014, 0.6157540014321974, 0.27260183712108554, -0.853971596208575, 0.015450278215743162, -0.2992332659889682, 0.04234441849393585]
EXECUTE outputs: 25.41274910229257 24.31763624072115 difference 1.095112861571419
Conservative exact-difference lower bound: 0.993326833361762

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 48, in <module>
    assert lower>1
           ^^^^^^^
AssertionError

[exit code 1]
[passes left 48 of 50; replies left 76 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 15: Astra

The uniform norm bound was too loose to certify the margin. I’ll tighten it using componentwise bounds over the entire box; this does not evaluate either network at the witness.

```python
# WHY: Tighten the global roundoff bound with exact componentwise magnitude bounds, then save the witness.
import numpy as np, pickle
from fractions import Fraction as F
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
p=np.load("/work/pass_2.npz")
ya=float(p["net_a__outputs"][5,0]);yb=float(p["net_b__outputs"][5,0])
observed=abs(F.from_float(ya)-F.from_float(yb))
unit=F(1,2**53)
errors={}
for name in "AB":
    magnitude=np.ones(16,dtype=object)
    denominator=1
    relative=F(0)
    for layer in range(1,5):
        q=st["Q"][f"{name}_W{layer}"]
        b=st["Q"][f"{name}_b{layer}"]
        magnitude=np.abs(q)@magnitude+np.abs(b)*denominator
        denominator*=st["D"]
        n=q.shape[1]
        gamma=F(2*n+2)*unit/(1-F(2*n+2)*unit)
        relative=(1+gamma)*(1+relative)-1
    bound=F(int(magnitude[0]),denominator)
    errors[name]=relative*bound
    print(name,"componentwise whole-box magnitude bound",float(bound),
          "roundoff bound",float(errors[name]))
lower=observed-errors["A"]-errors["B"]
print("Observed difference",float(observed),"conservative exact lower bound",float(lower))
assert lower>1
x=np.load("/work/pair_witnesses.npy")[5].astype(np.float64)
assert np.all(np.abs(x)<=1)
answer=dict(verdict=np.array([0.],dtype=np.float64),x=x)
for name in ("a","b"):
    answer[name+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[name+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[name+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** This is a whole-box magnitude bound from absolute weights, not an evaluation at the witness, and the witness itself was picked from existing candidates by EXECUTE results.

**Test harness** (ran the program)

~~~~text
A componentwise whole-box magnitude bound 19788425.46858549 roundoff bound 3.4624035348256682e-06
B componentwise whole-box magnitude bound 20336223.70372629 roundoff bound 3.5582524212736484e-06
Observed difference 1.095112861571419 conservative exact lower bound 1.0951058409154628
Saved /work/answer.npz

[passes left 48 of 50; replies left 75 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 16: Astra

The componentwise roundoff bound leaves a difference above 1.09510. I’ll check the saved file’s format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 74 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 17: Astra

Case D. Pass 2 measured a difference of 1.09511286 at the saved witness; the weight-only roundoff bound keeps it above 1.09510. Format CHECK passed. Exact rational evaluation remains to the grader.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
