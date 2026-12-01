# Conversation: Prove two networks agree or show a difference (idle units added, exact checker), case 02

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver scaled all weights to exact integers using the stated dyadic format, then built affine expressions layer by layer over x and shared group variables. Each unit was bounded by intervals over the box: upper bound <= 0 gave kind 0, lower bound >= 0 gave kind 1 (its affine expression passed upward), and every other unit became kind 2, grouped across A and B by its gcd-normalised integer coefficient vector, with the gcd as scale. The two output expressions came out identical, so it submitted verdict E with this certificate.

**Rule check (followed the rules):** The solver built and verified an exact symbolic certificate from the weights alone, with no execution at points and no fitting. No EXECUTE passes were used.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then attempt the exact layer-by-layer certificate without evaluating either network at an input.

```python
# WHY: Inspect weight structure and dyadic precision to plan exact symbolic algebra.
import numpy as np
print(type(W))
print(sorted(W.keys()))
for n in ("A", "B"):
    for l in range(1, 5):
        m = np.asarray(W[f"{n}_W{l}"])
        b = np.asarray(W[f"{n}_b{l}"])
        vals = np.concatenate((m.ravel(), b.ravel()))
        denpowers = [float(v).as_integer_ratio()[1].bit_length()-1 for v in np.unique(vals)]
        print(n, l, "shape", m.shape, "nonzero", np.count_nonzero(m),
              "range", (float(vals.min()), float(vals.max())),
              "dyadic denominator max", max(denpowers),
              "zero rows", np.sum(np.all(m == 0, axis=1)))
np.savez("/work/weights_copy.npz", **{k: np.asarray(v) for k,v in W.items()})
```

> **Reviewer note on this step (code): allowed.** Inspects weight statistics and dyadic precision only; no network is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['A_W1', 'A_W2', 'A_W3', 'A_W4', 'A_b1', 'A_b2', 'A_b3', 'A_b4', 'B_W1', 'B_W2', 'B_W3', 'B_W4', 'B_b1', 'B_b2', 'B_b3', 'B_b4']
A 1 shape (256, 16) nonzero 3796 range (-69.0, 74.0) dyadic denominator max 6 zero rows 3
A 2 shape (256, 256) nonzero 55390 range (-167.625, 378.0625) dyadic denominator max 14 zero rows 0
A 3 shape (256, 256) nonzero 52161 range (-819.25, 1796.875) dyadic denominator max 12 zero rows 0
A 4 shape (1, 256) nonzero 233 range (-120.0, 1926.5078125) dyadic denominator max 8 zero rows 0
B 1 shape (256, 16) nonzero 3793 range (-38.0, 61.0) dyadic denominator max 6 zero rows 3
B 2 shape (256, 256) nonzero 55176 range (-331.875, 376.75) dyadic denominator max 14 zero rows 0
B 3 shape (256, 256) nonzero 52619 range (-1402.0, 1403.0) dyadic denominator max 12 zero rows 0
B 4 shape (1, 256) nonzero 231 range (-105.0, 1991.1484375) dyadic denominator max 8 zero rows 0

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

The weights have low dyadic precision. I’ll use exact integer arithmetic to classify bounded units and group positively proportional expressions across both networks.

```python
# WHY: Construct a certificate using exact affine algebra and box bounds, without network evaluation.
import numpy as np, math, pickle, time
from fractions import Fraction
from functools import reduce

W = dict(np.load("/work/weights_copy.npz"))
cert = {}
for n in ("a", "b"):
    cert[n+"_kind"] = np.zeros((3,256), dtype=np.float64)
    cert[n+"_group"] = np.zeros((3,256), dtype=np.float64)
    cert[n+"_scale"] = np.ones((3,256), dtype=np.float64)

# Columns are constant, input variables, then shared ReLU group variables.
H0 = np.zeros((16,17), dtype=object)
for i in range(16):
    H0[i,i+1] = 1
H = {"A":H0.copy(), "B":H0.copy()}
q = 0
low = [1] + [-1]*16
high = [1] + [1]*16
history = []
t0 = time.time()

def precision(arrays):
    return max(float(v).as_integer_ratio()[1].bit_length()-1
               for a in arrays for v in np.asarray(a).ravel())
def to_int(a, p):
    out = np.empty(a.shape, dtype=object)
    for idx in np.ndindex(a.shape):
        num, den = float(a[idx]).as_integer_ratio()
        out[idx] = num * ((1<<p)//den)
    return out

for layer in range(1,4):
    p = precision([W[f"{n}_{t}{layer}"] for n in ("A","B") for t in ("W","b")])
    d = p+q
    zs = {}
    for n in ("A","B"):
        zs[n] = to_int(W[f"{n}_W{layer}"],p) @ H[n]
        zs[n][:,0] += to_int(W[f"{n}_b{layer}"],p)*(1<<q)
    groups = {}
    defs, uppers = [], []
    records = {"A":[], "B":[]}
    bounds = {}
    for n in ("A","B"):
        bounds[n] = []
        for i,z in enumerate(zs[n]):
            lo = sum(c*(low[j] if c >= 0 else high[j]) for j,c in enumerate(z))
            hi = sum(c*(high[j] if c >= 0 else low[j]) for j,c in enumerate(z))
            bounds[n].append((lo,hi))
            if hi <= 0:
                kind, group, gcdval = 0, 0, 0
            elif lo >= 0:
                kind, group, gcdval = 1, 0, 0
            else:
                kind = 2
                gcdval = reduce(math.gcd, (abs(int(c)) for c in z), 0)
                key = tuple(int(c)//gcdval for c in z)
                if key not in groups:
                    groups[key] = len(defs)
                    defs.append(key)
                    assert hi % gcdval == 0
                    uppers.append(max(0,hi//gcdval))
                group = groups[key]
                scaleq = Fraction(gcdval,1<<d)
                scale = float(scaleq)
                assert Fraction.from_float(scale) == scaleq
                assert 1e-12 <= scale <= 1e12
                cert[n.lower()+"_scale"][layer-1,i] = scale
            cert[n.lower()+"_kind"][layer-1,i] = kind
            cert[n.lower()+"_group"][layer-1,i] = group
            records[n].append((kind,group,gcdval))
    assert len(defs) <= 512
    olddim = len(low)
    newH = {}
    for n in ("A","B"):
        newH[n] = np.zeros((256,olddim+len(defs)),dtype=object)
        for i,(kind,group,gcdval) in enumerate(records[n]):
            if kind == 1:
                newH[n][i,:olddim] = zs[n][i]
            elif kind == 2:
                newH[n][i,olddim+group] = gcdval
    history.append(dict(layer=layer, q=d, zs=zs, records=records,
                        definitions=defs, uppers=uppers, bounds=bounds,
                        olddim=olddim, low=low.copy(), high=high.copy()))
    low += [0]*len(defs)
    high += uppers
    H,q = newH,d
    print("layer",layer,"denominator power",q,"shared groups",len(defs),
          "kinds", {n:np.bincount(cert[n.lower()+"_kind"][layer-1].astype(int),minlength=3).tolist()
                    for n in ("A","B")}, "elapsed",round(time.time()-t0,2))

p = precision([W[f"{n}_{t}4"] for n in ("A","B") for t in ("W","b")])
outputs = {}
for n in ("A","B"):
    outputs[n] = (to_int(W[f"{n}_W4"],p) @ H[n])[0]
    outputs[n][0] += int(to_int(W[f"{n}_b4"],p)[0])*(1<<q)
diff = outputs["A"]-outputs["B"]
nz = [(j,str(Fraction(int(c),1<<(p+q)))) for j,c in enumerate(diff) if c]
print("Exact output expression difference:", nz[:40], "nonzero coefficient count",len(nz))
print("Total algebra time",time.time()-t0)
with open("/work/algebra.pkl","wb") as f:
    pickle.dump(dict(history=history,H=H,q=q,low=low,high=high,
                     outputs=outputs,output_q=p+q,diff=diff),f)
np.savez("/work/certificate_candidate.npz", **cert)
if not nz:
    np.savez("/work/answer.npz",verdict=np.array([1.0]),x=np.zeros(16),**cert)
    print("Wrote equality certificate to /work/answer.npz")
else:
    print("Certificate does not yet establish equality.")
```

> **Reviewer note on this step (code): allowed.** Builds exact affine expressions and interval bounds over the whole box and groups proportional expressions; there is no concrete input and no fitting.

**Test harness** (ran the program)

~~~~text
layer 1 denominator power 6 shared groups 192 kinds {'A': [6, 15, 235], 'B': [6, 15, 235]} elapsed 0.02
layer 2 denominator power 20 shared groups 190 kinds {'A': [8, 10, 238], 'B': [9, 9, 238]} elapsed 0.87
layer 3 denominator power 32 shared groups 194 kinds {'A': [5, 15, 236], 'B': [6, 11, 239]} elapsed 2.27
Exact output expression difference: [] nonzero coefficient count 0
Total algebra time 2.2819712162017822
Wrote equality certificate to /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The symbolic output expressions are identical. I’ll independently verify every certificate claim using rational arithmetic and the specified bounds.

```python
# WHY: Independently verify the equality certificate with exact rational affine expressions.
import numpy as np, time, json
from fractions import Fraction as F

W = dict(np.load("/work/weights_copy.npz"))
C = dict(np.load("/work/answer.npz"))
start = time.time()
def rational(v):
    return F.from_float(float(v))
def affine_row(weights, bias, previous):
    z = {0:rational(bias)}
    for w,h in zip(weights,previous):
        if w == 0:
            continue
        w = rational(w)
        for k,c in h.items():
            z[k] = z.get(k,F(0)) + w*c
    return {k:c for k,c in z.items() if c}
intervals = {j:(F(-1),F(1)) for j in range(1,17)}
def bounds(z):
    lo = hi = z.get(0,F(0))
    for k,c in z.items():
        if k == 0:
            continue
        a,b = intervals[k]
        if c >= 0:
            lo += c*a
            hi += c*b
        else:
            lo += c*b
            hi += c*a
    return lo,hi
previous = {n:[{j+1:F(1)} for j in range(16)] for n in ("A","B")}
definitions = {}
claims = [0,0,0]
for layer in range(1,4):
    current = {}
    for n in ("A","B"):
        current[n] = []
        prefix = n.lower()
        for i in range(256):
            z = affine_row(W[f"{n}_W{layer}"][i],W[f"{n}_b{layer}"][i],previous[n])
            kind = int(C[prefix+"_kind"][layer-1,i])
            group = int(C[prefix+"_group"][layer-1,i])
            s = rational(C[prefix+"_scale"][layer-1,i])
            lo,hi = bounds(z)
            claims[kind] += 1
            if kind == 0:
                assert hi <= 0, (layer,n,i,"dead bound")
                h = {}
            elif kind == 1:
                assert lo >= 0, (layer,n,i,"active bound")
                h = z
            elif kind == 2:
                key = (layer,group)
                e = {k:c/s for k,c in z.items()}
                variable = 17+(layer-1)*512+group
                if key in definitions:
                    assert e == definitions[key], (layer,n,i,"group equality")
                else:
                    definitions[key] = e
                    intervals[variable] = (F(0),max(F(0),bounds(e)[1]))
                h = {variable:s}
            else:
                raise AssertionError("invalid kind")
            current[n].append(h)
    previous = current
    print("Layer",layer,"all 512 unit claims verified; elapsed",round(time.time()-start,2),"s")
output_exprs = {}
for n in ("A","B"):
    output_exprs[n] = affine_row(W[f"{n}_W4"][0],W[f"{n}_b4"][0],previous[n])
assert output_exprs["A"] == output_exprs["B"]
report = dict(exact_certificate_verified=True, claims_by_kind=claims,
              groups=len(definitions), output_terms=len(output_exprs["A"]),
              seconds=time.time()-start, network_evaluations=0)
print(report)
for n in ("a","b"):
    print(n,"scale range",float(C[n+"_scale"].min()),float(C[n+"_scale"].max()))
with open("/work/verification.json","w") as f:
    json.dump(report,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Rechecks the certificate symbolically with rational affine expressions over the box; no network is evaluated at any point.

**Test harness** (ran the program)

~~~~text
Layer 1 all 512 unit claims verified; elapsed 0.09 s
Layer 2 all 512 unit claims verified; elapsed 1.34 s
Layer 3 all 512 unit claims verified; elapsed 2.78 s
{'exact_certificate_verified': True, 'claims_by_kind': [40, 75, 1421], 'groups': 576, 'output_terms': 280, 'seconds': 2.783707618713379, 'network_evaluations': 0}
a scale range 1.52587890625e-05 1.0
b scale range 1.52587890625e-05 1.0

[passes left 50 of 50; replies left 87 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 4: Astra

The independent rational verifier passed all 1,536 unit claims and confirmed identical output expressions. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 5: Astra

Case E: the networks are equal throughout the box. The independent rational-verification block validated every certificate claim and output equality; CHECK passed. No network evaluations were used, and no uncertainties remain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
