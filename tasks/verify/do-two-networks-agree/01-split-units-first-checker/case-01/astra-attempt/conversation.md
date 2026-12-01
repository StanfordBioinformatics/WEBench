# Conversation: Prove two networks agree or show a difference (split units, first checker), case 01

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Layer by layer, the solver substituted each unit's expression into the layer above as scale*g[l-1,group], giving every pre-activation as an affine expression in x and the lower-layer g variables. It divided each expression by its gcd scale (from the dyadic integer ratios) and grouped units whose normalized expressions were identical; interval bounds found no unit with a fixed sign, so all 256 units in every layer became kind 2. Group u-bounds came from interval bounds, the two output expressions matched exactly, and it submitted verdict 1.0 with that certificate.

**Rule check (followed the rules):** The solver built and verified an equivalence certificate using symbolic affine expressions and interval bounds over the whole box. It made no pointwise evaluation, fitting or EXECUTE call.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then try to build the certificate by symbolic substitution and interval bounds. This does not evaluate either network at specific inputs.

```python
# WHY: Inspect the supplied weight arrays and save a local copy for algebraic analysis.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for key in W:
    a = np.asarray(W[key])
    print(key, a.shape, a.dtype, "nonzero", np.count_nonzero(a),
          "range", (a.min(), a.max()))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Only inspects and copies weight arrays; it computes no network output or activation.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A_W1 (256, 16) float64 nonzero 3854 range (np.float64(-8.0), np.float64(8.0))
A_b1 (256,) float64 nonzero 238 range (np.float64(-12.0), np.float64(12.0))
A_W2 (256, 256) float64 nonzero 60726 range (np.float64(-96.0), np.float64(33.75))
A_b2 (256,) float64 nonzero 254 range (np.float64(-14.0), np.float64(376.875))
A_W3 (256, 256) float64 nonzero 56998 range (np.float64(-42.0), np.float64(42.0))
A_b3 (256,) float64 nonzero 244 range (np.float64(-16.0), np.float64(16.0))
A_W4 (1, 256) float64 nonzero 232 range (np.float64(-488.0), np.float64(488.0))
A_b4 (1,) float64 nonzero 1 range (np.float64(7.625), np.float64(7.625))
B_W1 (256, 16) float64 nonzero 3850 range (np.float64(-8.0), np.float64(8.0))
B_b1 (256,) float64 nonzero 238 range (np.float64(-12.0), np.float64(12.0))
B_W2 (256, 256) float64 nonzero 60835 range (np.float64(-91.5), np.float64(30.5))
B_b2 (256,) float64 nonzero 254 range (np.float64(-13.0), np.float64(381.75))
B_W3 (256, 256) float64 nonzero 57000 range (np.float64(-24.0), np.float64(32.0))
B_b3 (256,) float64 nonzero 243 range (np.float64(-16.0), np.float64(16.0))
B_W4 (1, 256) float64 nonzero 227 range (np.float64(-610.0), np.float64(610.0))
B_b4 (1,) float64 nonzero 1 range (np.float64(7.625), np.float64(7.625))

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll classify units whose signs are fixed by interval bounds and group the remaining units by identical pre-activations up to positive scaling.

```python
# WHY: Construct a candidate equivalence certificate using only symbolic affine expressions
# and interval bounds over the entire box; no network is evaluated at an input.
import numpy as np
import math
from functools import reduce

W = dict(np.load("/work/weights.npz"))
D = 16 + 3*512 + 1
lo = np.zeros(D-1)
hi = np.zeros(D-1)
lo[:16] = -1
hi[:16] = 1

def bounds(e):
    c = e[..., -1]
    a = e[..., :-1]
    return (c + np.maximum(a, 0) @ lo + np.minimum(a, 0) @ hi,
            c + np.maximum(a, 0) @ hi + np.minimum(a, 0) @ lo)

def primitive(e):
    nz = e[e != 0]
    ratios = [float(v).as_integer_ratio() for v in nz]
    den = max(d for n,d in ratios)
    ints = [n*(den//d) for n,d in ratios]
    num = reduce(math.gcd, (abs(v) for v in ints))
    s = num / den
    return e / s, s

cert = {}
H = {}
history = {}
groups = {}
for N in ("A", "B"):
    for name in ("kind", "group"):
        cert[N.lower()+"_"+name] = np.zeros((3,256))
    cert[N.lower()+"_scale"] = np.ones((3,256))
    H[N] = np.zeros((16,D))
    H[N][np.arange(16), np.arange(16)] = 1

for layer in range(1,4):
    reps, lookup, members = [], {}, []
    for N in ("A", "B"):
        P = W[f"{N}_W{layer}"] @ H[N]
        P[:,-1] += W[f"{N}_b{layer}"]
        lower, upper = bounds(P)
        out = np.zeros_like(P)
        for i,e in enumerate(P):
            if upper[i] <= 0:
                kind = 0
            elif lower[i] >= 0:
                kind = 1
                out[i] = e
            else:
                kind = 2
                ref, scale = primitive(e)
                ref[ref == 0] = 0
                key = ref.tobytes()
                if key not in lookup:
                    k = len(reps)
                    lookup[key] = k
                    reps.append(ref)
                    members.append([])
                    assert k < 512
                    _, u = bounds(ref)
                    hi[16+(layer-1)*512+k] = max(0, u)
                k = lookup[key]
                members[k].append((N,i))
                cert[N.lower()+"_group"][layer-1,i] = k
                cert[N.lower()+"_scale"][layer-1,i] = scale
                out[i,16+(layer-1)*512+k] = scale
            cert[N.lower()+"_kind"][layer-1,i] = kind
        history[f"{N}_P{layer}"] = P
        history[f"{N}_L{layer}"] = lower
        history[f"{N}_U{layer}"] = upper
        H[N] = out
        counts = np.bincount(cert[N.lower()+"_kind"][layer-1].astype(int),minlength=3)
        print("layer",layer,N,"kind counts",counts,
              "scale range", cert[N.lower()+"_scale"][layer-1].min(),
              cert[N.lower()+"_scale"][layer-1].max())
    groups[f"reps{layer}"] = np.array(reps)
    history[f"members{layer}"] = np.array([str(m) for m in members])
    shared = sum(len({N for N,i in m}) == 2 for m in members)
    print("groups",len(reps),"shared across networks",shared,
          "largest primitive coefficient",np.max(np.abs(reps)) if reps else 0)

Y = {}
for N in ("A","B"):
    Y[N] = W[f"{N}_W4"] @ H[N]
    Y[N][0,-1] += W[f"{N}_b4"][0]
diff = Y["A"]-Y["B"]
print("Output expression discrepancy:",np.max(np.abs(diff)),
      "nonzero terms",np.count_nonzero(diff),
      "A coefficient max",np.max(np.abs(Y["A"])))
print("Nonzero difference terms:",[(int(i),float(diff[0,i])) for i in np.flatnonzero(diff)][:80])
np.savez("/work/candidate_cert.npz", **cert)
np.savez("/work/symbolic.npz", **history, **groups, lo=lo, hi=hi, YA=Y["A"], YB=Y["B"])
```

> **Reviewer note on this step (code): allowed.** Composes symbolic affine expressions and interval bounds over the full box with no concrete input, so it is certificate construction, not execution or fitting.

**Test harness** (ran the program)

~~~~text
layer 1 A kind counts [  0   0 256] scale range 0.015625 1.0
layer 1 B kind counts [  0   0 256] scale range 0.015625 1.0
groups 218 shared across networks 218 largest primitive coefficient 12.0
layer 2 A kind counts [  0   0 256] scale range 0.000244140625 0.0625
layer 2 B kind counts [  0   0 256] scale range 0.000244140625 0.0625
groups 210 shared across networks 210 largest primitive coefficient 24432.0
layer 3 A kind counts [  0   0 256] scale range 1.52587890625e-05 0.0009765625
layer 3 B kind counts [  0   0 256] scale range 1.52587890625e-05 0.0009765625
groups 200 shared across networks 200 largest primitive coefficient 16384.0
Output expression discrepancy: 0.0 nonzero terms 0 A coefficient max 7.625
Nonzero difference terms: []

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The symbolic construction found shared groups in every layer and identical output expressions. I’ll independently verify all group identities with exact rational arithmetic before saving the certificate.

```python
# WHY: Independently verify the certificate using exact rational algebra over the
# full domain, then save the required answer arrays. No pointwise evaluation occurs.
import numpy as np
from fractions import Fraction as F

W = dict(np.load("/work/weights.npz"))
C = dict(np.load("/work/candidate_cert.npz"))
K = -1

def frac(v):
    return F.from_float(float(v))

def add_scaled(dst, src, a):
    if not a:
        return
    for j,c in src.items():
        value = dst.get(j, F(0)) + a*c
        if value:
            dst[j] = value
        elif j in dst:
            del dst[j]

def affine_row(weights, inputs, bias):
    e = {}
    if bias:
        e[K] = frac(bias)
    for w,h in zip(weights,inputs):
        if w:
            add_scaled(e,h,frac(w))
    return e

intervals = {i:(F(-1),F(1)) for i in range(16)}

def exact_bounds(e):
    low = high = e.get(K,F(0))
    for j,c in e.items():
        if j == K:
            continue
        a,b = intervals[j]
        low += c*(a if c >= 0 else b)
        high += c*(b if c >= 0 else a)
    return low,high

for N in ("a","b"):
    assert np.all(C[N+"_kind"] == 2)
    assert np.all((C[N+"_group"] >= 0) & (C[N+"_group"] <= 511))
    assert np.all(C[N+"_group"] == np.floor(C[N+"_group"]))
    assert np.all((C[N+"_scale"] >= 1e-12) & (C[N+"_scale"] <= 1e12))

H = {N:[{i:F(1)} for i in range(16)] for N in ("A","B")}
group_counts = []
identities = 0
for layer in range(1,4):
    refs = {}
    for N in ("A","B"):
        out = []
        for i in range(256):
            e = affine_row(W[f"{N}_W{layer}"][i],H[N],W[f"{N}_b{layer}"][i])
            g = int(C[N.lower()+"_group"][layer-1,i])
            s = frac(C[N.lower()+"_scale"][layer-1,i])
            normalized = {j:c/s for j,c in e.items()}
            if g in refs:
                assert normalized == refs[g], (layer,N,i,g)
                identities += 1
            else:
                refs[g] = normalized
                _,u = exact_bounds(normalized)
                intervals[16+(layer-1)*512+g] = (F(0),max(F(0),u))
            out.append({16+(layer-1)*512+g:s})
        H[N] = out
    group_counts.append(len(refs))
    print("Exact verification: layer",layer,"groups",len(refs))

Y = {}
for N in ("A","B"):
    Y[N] = affine_row(W[f"{N}_W4"][0],H[N],W[f"{N}_b4"][0])
assert Y["A"] == Y["B"]
print("All",identities,"non-representative group identities agree exactly.")
print("Output expressions agree exactly;",len(Y["A"]),"nonzero terms.")
print("All comparisons are exact, not tolerance-based.")

answer = dict(verdict=np.array([1.0]), x=np.zeros(16), **C)
expected = {"verdict","x","a_kind","a_group","a_scale","b_kind","b_group","b_scale"}
assert set(answer) == expected
assert all(v.dtype == np.float64 and np.all(np.isfinite(v)) for v in answer.values())
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Exact rational verification of affine expressions over symbolic variables; no specific input is evaluated.

**Test harness** (ran the program)

~~~~text
Exact verification: layer 1 groups 218
Exact verification: layer 2 groups 210
Exact verification: layer 3 groups 200
All 908 non-representative group identities agree exactly.
Output expressions agree exactly; 188 nonzero terms.
All comparisons are exact, not tolerance-based.
Saved /work/answer.npz

[passes left 50 of 50; replies left 87 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 4: Astra

Exact rational verification passed for all group identities and the output equality. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 5: Astra

Case E: the networks are equal throughout the box. The exact-rational verification block confirmed all group identities and identical output expressions. Format CHECK passed. No EXECUTE calls were used; no uncertainty remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
