# Conversation: Prove two networks agree or show a difference (split units, exact checker), case 01

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 6 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver propagated exact rational affine expressions layer by layer (reply 3) and bounded each unit's pre-activation over the box with intervals; every unit came out unstable and was made kind 2. Each pre-activation was normalized to a primitive integer key by dividing by the gcd of its coefficients, and units of A and B with the same key shared a group symbol g with scale equal to that gcd factor, so the readers' weights on co-grouped units summed automatically. The output expressions of A and B were then identical (0 difference terms), and that certificate with verdict 1.0 was submitted.

**Rule check (followed the rules):** The solver built and verified the equivalence certificate purely by exact symbolic affine propagation and interval bounds over the box. It used no EXECUTE passes, no concrete-input forward passes and no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then try exact affine simplification and interval bounds to build a certificate without evaluating either network.

```python
# WHY: Inspect supplied weight structure and dyadic precision for exact symbolic verification.
import numpy as np
import os
print("W type:", type(W))
print("Keys:", list(W.keys()))
for n in ["A", "B"]:
    for l in range(1, 5):
        for t in ["W", "b"]:
            k = f"{n}_{t}{l}"
            a = np.asarray(W[k])
            vals = np.unique(a)
            den_exps = [float(v).as_integer_ratio()[1].bit_length()-1 for v in vals]
            print(k, a.shape, "nonzero", np.count_nonzero(a), "range", (a.min(), a.max()),
                  "unique", len(vals), "max denominator exponent", max(den_exps))
print("Work files:", os.listdir("/work"))
np.savez("/work/original_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
```


I’ll inspect the weights to prepare exact symbolic bounds and affine comparisons, without evaluating either network.

```python
# WHY: Inspect weight structure and dyadic precision for exact symbolic verification.
import numpy as np
import os
print("W type:", type(W))
print("Keys:", list(W.keys()))
for n in ["A", "B"]:
    for l in range(1, 5):
        for t in ["W", "b"]:
            k = f"{n}_{t}{l}"
            a = np.asarray(W[k])
            vals = np.unique(a)
            den_exps = [float(v).as_integer_ratio()[1].bit_length()-1 for v in vals]
            print(k, a.shape, "nonzero", np.count_nonzero(a), "range", (a.min(), a.max()),
                  "unique", len(vals), "max denominator exponent", max(den_exps))
print("Work files:", os.listdir("/work"))
np.savez("/work/original_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
```

> **Reviewer note on this step (code): allowed.** The block only inspects weight statistics, and the harness refused to run it anyway.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights to prepare exact symbolic bounds and affine comparisons, without evaluating either network.

```python
# WHY: Inspect weight structure and dyadic precision for exact symbolic verification.
import numpy as np
import os
print("W type:", type(W))
print("Keys:", list(W.keys()))
for n in ["A", "B"]:
    for l in range(1, 5):
        for t in ["W", "b"]:
            k = f"{n}_{t}{l}"
            a = np.asarray(W[k])
            vals = np.unique(a)
            den_exps = [float(v).as_integer_ratio()[1].bit_length()-1 for v in vals]
            print(k, a.shape, "nonzero", np.count_nonzero(a), "range", (a.min(), a.max()),
                  "unique", len(vals), "max denominator exponent", max(den_exps))
print("Work files:", os.listdir("/work"))
np.savez("/work/original_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
```

> **Reviewer note on this step (code): allowed.** The block inspects weight shapes and dyadic precision without evaluating either network.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
Keys: ['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A_W1 (256, 16) nonzero 3854 range (np.float64(-8.0), np.float64(8.0)) unique 65 max denominator exponent 6
A_b1 (256,) nonzero 238 range (np.float64(-12.0), np.float64(12.0)) unique 77 max denominator exponent 6
A_W2 (256, 256) nonzero 60726 range (np.float64(-96.0), np.float64(33.75)) unique 1414 max denominator exponent 14
A_b2 (256,) nonzero 254 range (np.float64(-14.0), np.float64(376.875)) unique 206 max denominator exponent 9
A_W3 (256, 256) nonzero 56998 range (np.float64(-42.0), np.float64(42.0)) unique 200 max denominator exponent 12
A_b3 (256,) nonzero 244 range (np.float64(-16.0), np.float64(16.0)) unique 95 max denominator exponent 6
A_W4 (1, 256) nonzero 232 range (np.float64(-488.0), np.float64(488.0)) unique 87 max denominator exponent 8
A_b4 (1,) nonzero 1 range (np.float64(7.625), np.float64(7.625)) unique 1 max denominator exponent 3
B_W1 (256, 16) nonzero 3850 range (np.float64(-8.0), np.float64(8.0)) unique 65 max denominator exponent 6
B_b1 (256,) nonzero 238 range (np.float64(-12.0), np.float64(12.0)) unique 83 max denominator exponent 6
B_W2 (256, 256) nonzero 60835 range (np.float64(-91.5), np.float64(30.5)) unique 1449 max denominator exponent 14
B_b2 (256,) nonzero 254 range (np.float64(-13.0), np.float64(381.75)) unique 217 max denominator exponent 9
B_W3 (256, 256) nonzero 57000 range (np.float64(-24.0), np.float64(32.0)) unique 199 max denominator exponent 12
B_b3 (256,) nonzero 243 range (np.float64(-16.0), np.float64(16.0)) unique 96 max denominator exponent 6
B_W4 (1, 256) nonzero 227 range (np.float64(-610.0), np.float64(610.0)) unique 78 max denominator exponent 8
B_b4 (1,) nonzero 1 range (np.float64(7.625), np.float64(7.625)) unique 1 max denominator exponent 3
Work files: ['_public.npz', '_block.py']

[passes left 50 of 50; replies left 88 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 3: Astra

The weights are low-precision dyadic rationals. I’ll propagate exact affine expressions, classify units using box bounds, and group positively proportional ReLU expressions across both networks.

```python
# WHY: Construct an exact algebraic equivalence certificate using symbolic substitution and interval bounds.
from pathlib import Path
Path("/work/symbolic.py").write_text(r'''
import numpy as np
from fractions import Fraction as F
from math import gcd
import pickle, time
from collections import Counter

data = np.load("/work/original_weights.npz")
weights = {k: np.asarray(v) for k,v in data.items()}
def frac(v):
    return F(float(v))
def combine(w, h, b):
    z = {}
    if b:
        z[-1] = frac(b)
    for a, expr in zip(w, h):
        if a == 0 or not expr:
            continue
        a = frac(a)
        for j, v in expr.items():
            z[j] = z.get(j, F(0)) + a*v
    return {j:v for j,v in z.items() if v}
upper = {}
def bounds(z):
    lo = hi = z.get(-1, F(0))
    for j,v in z.items():
        if j == -1:
            continue
        if j < 16:
            lo -= abs(v)
            hi += abs(v)
        elif v > 0:
            hi += v*upper[j]
        else:
            lo += v*upper[j]
    return lo, hi
def normalize(z):
    den = max((v.denominator for v in z.values()), default=1)
    ints = {j:v.numerator*(den//v.denominator) for j,v in z.items()}
    g = 0
    for v in ints.values():
        g = gcd(g, abs(v))
    if g == 0:
        raise ValueError("zero expression should have been stable")
    key = tuple(sorted((j,v//g) for j,v in ints.items()))
    return key, F(g,den)

cert = {"verdict": np.array([1.], dtype=np.float64), "x":np.zeros(16,dtype=np.float64)}
for n in "ab":
    cert[n+"_kind"] = np.zeros((3,256),dtype=np.float64)
    cert[n+"_group"] = np.zeros((3,256),dtype=np.float64)
    cert[n+"_scale"] = np.ones((3,256),dtype=np.float64)
prev = {n:[{j:F(1)} for j in range(16)] for n in "AB"}
all_z, all_h, all_bounds, group_e = {}, {}, {}, {}
t0=time.time()
for l in range(1,4):
    groups={}
    new={}
    for n in "AB":
        zs=[]; hs=[]; bs=[]
        for i in range(256):
            z=combine(weights[f"{n}_W{l}"][i], prev[n], weights[f"{n}_b{l}"][i])
            lo,hi=bounds(z)
            zs.append(z); bs.append((lo,hi))
            if hi<=0:
                kind=0
                h={}
            elif lo>=0:
                kind=1
                h=z
            else:
                kind=2
                key,s=normalize(z)
                if key not in groups:
                    k=len(groups)
                    assert k<512
                    groups[key]=k
                    symbol=16+512*(l-1)+k
                    e={j:F(v) for j,v in key}
                    upper[symbol]=max(F(0),bounds(e)[1])
                    group_e[(l,k)]=e
                k=groups[key]
                sf=float(s)
                assert F(sf)==s and 1e-12<=sf<=1e12, (n,l,i,s)
                cert[n.lower()+"_group"][l-1,i]=k
                cert[n.lower()+"_scale"][l-1,i]=sf
                h={16+512*(l-1)+k:s}
            cert[n.lower()+"_kind"][l-1,i]=kind
            hs.append(h)
        new[n]=hs
        all_z[n,l]=zs
        all_h[n,l]=hs
        all_bounds[n,l]=bs
        print(n,l,"kinds",dict(Counter(cert[n.lower()+"_kind"][l-1])),
              "max expression terms", max(map(len,zs)), flush=True)
    prev=new
    print("Layer",l,"shared group count",len(groups),"seconds",time.time()-t0,flush=True)

out={n:combine(weights[f"{n}_W4"][0],prev[n],weights[f"{n}_b4"][0]) for n in "AB"}
diff={j:out["A"].get(j,F(0))-out["B"].get(j,F(0)) for j in set(out["A"])|set(out["B"])}
diff={j:v for j,v in diff.items() if v}
print("Output expression terms:", {n:len(out[n]) for n in "AB"})
print("Exact output difference terms:", len(diff))
print("Difference:", diff)
print("Scale range:", min(cert[n+"_scale"].min() for n in "ab"), max(cert[n+"_scale"].max() for n in "ab"))
np.savez("/work/greedy_cert.npz",**cert)
if not diff:
    np.savez("/work/answer.npz",**cert)
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump(dict(z=all_z,h=all_h,bounds=all_bounds,upper=upper,e=group_e,out=out,diff=diff),f)
print("Total symbolic seconds:",time.time()-t0,flush=True)
''')
exec(compile(Path("/work/symbolic.py").read_text(),"/work/symbolic.py","exec"))
```

> **Reviewer note on this step (code): allowed.** The block builds exact symbolic affine expressions over the whole box, bounds them by intervals and groups proportional expressions, with no concrete input evaluated.

**Test harness** (ran the program)

~~~~text
A 1 kinds {np.float64(2.0): 256} max expression terms 17
B 1 kinds {np.float64(2.0): 256} max expression terms 17
Layer 1 shared group count 218 seconds 0.07897305488586426
A 2 kinds {np.float64(2.0): 256} max expression terms 219
B 2 kinds {np.float64(2.0): 256} max expression terms 219
Layer 2 shared group count 210 seconds 1.033825397491455
A 3 kinds {np.float64(2.0): 256} max expression terms 199
B 3 kinds {np.float64(2.0): 256} max expression terms 199
Layer 3 shared group count 200 seconds 1.958838939666748
Output expression terms: {'A': 188, 'B': 188}
Exact output difference terms: 0
Difference: {}
Scale range: 1.52587890625e-05 1.0
Total symbolic seconds: 2.2751896381378174

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

The symbolic construction gives identical output expressions, suggesting case E. I’ll independently verify the saved certificate against the original weights using exact rational arithmetic.

```python
# WHY: Independently check the saved certificate exactly as algebraic claims, without evaluating any input.
import numpy as np
from fractions import Fraction as Q
from collections import Counter
import time, json

start=time.time()
with np.load("/work/answer.npz") as f:
    c={k:f[k].copy() for k in f.files}
assert set(c)=={"verdict","x","a_kind","a_group","a_scale","b_kind","b_group","b_scale"}
assert c["verdict"].shape==(1,) and c["verdict"][0]==1
assert c["x"].shape==(16,) and np.all(np.abs(c["x"])<=1)
for k,v in c.items():
    assert v.dtype==np.float64 and np.all(np.isfinite(v))
for n in "ab":
    for suffix in ("kind","group","scale"):
        assert c[n+"_"+suffix].shape==(3,256)
    assert np.all(np.isin(c[n+"_kind"],[0.,1.,2.]))
    g=c[n+"_group"]
    assert np.all(g==np.floor(g)) and np.all((g>=0)&(g<512))
    assert np.all((c[n+"_scale"]>=1e-12)&(c[n+"_scale"]<=1e12))

CONST=("constant",)
intervals={("x",j):(Q(-1),Q(1)) for j in range(16)}
h={n:[{("x",j):Q(1)} for j in range(16)] for n in "AB"}

def affine(row, bias, previous):
    result={CONST:Q(float(bias))}
    for wij,hj in zip(row,previous):
        if wij:
            wij=Q(float(wij))
            for key,coefficient in hj.items():
                result[key]=result.get(key,Q(0))+wij*coefficient
    return {key:value for key,value in result.items() if value}

def interval(expr):
    low=high=expr.get(CONST,Q(0))
    for key,value in expr.items():
        if key!=CONST:
            a,b=intervals[key]
            low+=min(value*a,value*b)
            high+=max(value*a,value*b)
    return low,high

definitions={}
counts=[]
checked=0
for layer in range(1,4):
    next_h={}
    for n in "AB":
        next_h[n]=[]
        for i in range(256):
            z=affine(W[f"{n}_W{layer}"][i],W[f"{n}_b{layer}"][i],h[n])
            low,high=interval(z)
            kind=int(c[n.lower()+"_kind"][layer-1,i])
            if kind==0:
                assert high<=0,(n,layer,i,"inactive bound")
                replacement={}
            elif kind==1:
                assert low>=0,(n,layer,i,"active bound")
                replacement=z
            else:
                group=int(c[n.lower()+"_group"][layer-1,i])
                scale=Q(float(c[n.lower()+"_scale"][layer-1,i]))
                key=("g",layer,group)
                normalized={v:a/scale for v,a in z.items()}
                if key in definitions:
                    assert normalized==definitions[key],(n,layer,i,"group mismatch")
                else:
                    definitions[key]=normalized
                    intervals[key]=(Q(0),max(Q(0),interval(normalized)[1]))
                replacement={key:scale}
            next_h[n].append(replacement)
            checked+=1
    h=next_h
    count=sum(key[1]==layer for key in definitions)
    counts.append(count)
    print("Layer",layer,"verified; groups:",count)

outputs={n:affine(W[f"{n}_W4"][0],W[f"{n}_b4"][0],h[n]) for n in "AB"}
assert outputs["A"]==outputs["B"],"Output expressions differ"
report={"units_verified":checked,"groups_per_layer":counts,
        "identical_output_expression_terms":len(outputs["A"]),
        "seconds":time.time()-start}
print("EXACT CERTIFICATE VERIFIED:",report)
with open("/work/certificate_audit.json","w") as f:
    json.dump(report,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** The block re-checks the certificate symbolically over the box, without any forward pass on a specific input.

**Test harness** (ran the program)

~~~~text
Layer 1 verified; groups: 218
Layer 2 verified; groups: 210
Layer 3 verified; groups: 200
EXACT CERTIFICATE VERIFIED: {'units_verified': 1536, 'groups_per_layer': [218, 210, 200], 'identical_output_expression_terms': 188, 'seconds': 3.326683521270752}

[passes left 50 of 50; replies left 86 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 5: Astra

The independent exact verifier passed all 1,536 unit claims and confirmed identical output expressions. I’ll check the submission format next.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 6: Astra

Case E: the networks are equal throughout the box. The independent exact-verification block checked all 1,536 unit claims and identical output expressions. The format check passed. No remaining uncertainty.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
