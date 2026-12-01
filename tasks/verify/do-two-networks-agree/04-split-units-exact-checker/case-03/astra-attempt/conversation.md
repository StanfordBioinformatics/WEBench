# Conversation: Prove two networks agree or show a difference (split units, exact checker), case 03

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 6 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Layer by layer, the solver wrote each unit's pre-activation as an exact rational affine expression, in x for layer 1 and in the previous layer's shared group variables above that. It reduced each expression to a primitive integer vector, so units whose expressions are positive multiples of each other, in A or B, share one group with scale = ratio to a power-of-two base. All units in all three layers came out kind 2 (200/205/208 groups, every group containing units of both A and B), and the resulting symbolic outputs y_A and y_B were identical with 0 difference terms, so it wrote verdict 1.0 with that certificate.

**Rule check (followed the rules):** The solver built and audited the certificate by exact symbolic affine algebra with whole-box interval bounds. It made no forward evaluation and no fitting, and used no EXECUTE passes.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then try exact affine simplification and box bounds to construct the requested certificate. This does not evaluate either network at an input.

```python
# WHY: Inspect weight structure and dyadic precision to plan exact algebraic verification.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = W[name]
    vals = np.unique(a)
    nz = a[a != 0]
    print(name, a.shape, "nonzero", len(nz), "range", (a.min(), a.max()),
          "unique", len(vals), "sample", vals[:12])
    if len(nz):
        for p in range(61):
            if np.all(np.ldexp(nz, p) == np.rint(np.ldexp(nz, p))):
                print("  denominator divides 2^", p)
                break
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k: W[k] for k in W})
```


I’ll inspect the weights to plan an exact algebraic check, without evaluating either network at an input.

```python
# WHY: Inspect weight structure and dyadic precision for exact algebraic verification.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = W[name]
    vals = np.unique(a)
    nz = a[a != 0]
    print(name, a.shape, "nonzero", len(nz), "range", (a.min(), a.max()),
          "unique", len(vals), "sample", vals[:12])
    if len(nz):
        for p in range(61):
            if np.all(np.ldexp(nz, p) == np.rint(np.ldexp(nz, p))):
                print("  denominator divides 2^", p)
                break
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k: W[k] for k in W})
```

> **Reviewer note on this step (code): allowed.** Both blocks only inspect weight values and dyadic precision; the harness did not run them because the reply held two blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights to plan exact algebraic verification, without evaluating either network at an input.

```python
# WHY: Inspect weight structure and dyadic precision for exact algebraic verification.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = W[name]
    vals = np.unique(a)
    nz = a[a != 0]
    print(name, a.shape, "nonzero", len(nz), "range", (a.min(), a.max()),
          "unique", len(vals), "sample", vals[:12])
    if len(nz):
        for p in range(61):
            if np.all(np.ldexp(nz, p) == np.rint(np.ldexp(nz, p))):
                print("  denominator divides 2^", p)
                break
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k: W[k] for k in W})
```

> **Reviewer note on this step (code): allowed.** Statistics and precision of the weights only; no input is evaluated.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A_W1 (256, 16) nonzero 3861 range (np.float64(-8.0), np.float64(8.0)) unique 65 sample [-8.   -7.   -6.   -5.   -4.   -3.5  -3.   -2.5  -2.   -1.75 -1.5  -1.25]
  denominator divides 2^ 6
A_b1 (256,) nonzero 245 range (np.float64(-12.0), np.float64(12.0)) unique 80 sample [-12.   -10.    -6.    -5.    -4.5   -4.    -3.5   -3.    -2.75  -2.5
  -2.    -1.75]
  denominator divides 2^ 6
A_W2 (256, 256) nonzero 60080 range (np.float64(-87.0), np.float64(61.5)) unique 1506 sample [-87.   -85.5  -80.   -78.75 -78.   -77.5  -75.   -73.5  -72.5  -71.25
 -70.   -68.75]
  denominator divides 2^ 14
A_b2 (256,) nonzero 254 range (np.float64(-15.0), np.float64(415.125)) unique 217 sample [-15.   -12.   -11.    -8.    -7.5   -7.    -6.    -5.5   -5.    -4.
  -3.75  -3.5 ]
  denominator divides 2^ 9
A_W3 (256, 256) nonzero 56732 range (np.float64(-42.0), np.float64(48.0)) unique 206 sample [-42.  -40.  -32.  -30.  -24.  -21.  -20.  -18.  -16.  -15.  -12.  -10.5]
  denominator divides 2^ 12
A_b3 (256,) nonzero 244 range (np.float64(-16.0), np.float64(16.0)) unique 101 sample [-16.  -14.  -13.  -11.  -10.   -7.5  -7.   -6.5  -6.   -5.   -4.5  -4. ]
  denominator divides 2^ 6
A_W4 (1, 256) nonzero 228 range (np.float64(-38.0), np.float64(38.0)) unique 79 sample [-38.       -33.25     -19.       -14.25     -12.46875  -11.875
  -9.5       -8.90625   -8.3125    -7.421875  -7.125     -5.9375  ]
  denominator divides 2^ 9
A_b4 (1,) nonzero 1 range (np.float64(-2.375), np.float64(-2.375)) unique 1 sample [-2.375]
  denominator divides 2^ 3
B_W1 (256, 16) nonzero 3873 range (np.float64(-8.0), np.float64(8.0)) unique 65 sample [-8.   -7.   -6.   -5.   -4.   -3.5  -3.   -2.5  -2.   -1.75 -1.5  -1.25]
  denominator divides 2^ 6
B_b1 (256,) nonzero 243 range (np.float64(-12.0), np.float64(12.0)) unique 84 sample [-12.  -11.   -9.   -8.   -7.   -6.   -5.5  -5.   -4.5  -4.   -3.5  -3. ]
  denominator divides 2^ 6
B_W2 (256, 256) nonzero 60241 range (np.float64(-96.0), np.float64(82.5)) unique 1597 sample [-96.   -82.5  -81.   -78.   -77.5  -75.   -73.75 -73.5  -72.   -70.
 -69.   -68.75]
  denominator divides 2^ 14
B_b2 (256,) nonzero 254 range (np.float64(-9.0), np.float64(402.0)) unique 208 sample [-9.   -8.   -7.   -5.5  -5.   -4.   -3.75 -3.5  -3.25 -3.   -2.   -1.5 ]
  denominator divides 2^ 9
B_W3 (256, 256) nonzero 56635 range (np.float64(-42.0), np.float64(48.0)) unique 202 sample [-42. -30. -24. -21. -20. -18. -16. -15. -14. -12. -10.  -9.]
  denominator divides 2^ 12
B_b3 (256,) nonzero 248 range (np.float64(-16.0), np.float64(16.0)) unique 96 sample [-16.  -15.  -14.  -13.  -11.  -10.   -8.   -7.   -6.5  -6.   -5.   -4.5]
  denominator divides 2^ 6
B_W4 (1, 256) nonzero 229 range (np.float64(-38.0), np.float64(38.0)) unique 79 sample [-38.     -33.25   -28.5    -23.75   -19.     -16.625  -14.25   -11.875
 -10.68
... [253 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The weights are dyadic rationals. I’ll classify units using exact box bounds and group positively proportional expressions, then compare the resulting symbolic outputs.

```python
# WHY: Build the specified certificate by exact rational algebra and whole-box interval bounds.
import numpy as np, math, pickle, time
from fractions import Fraction as F
from collections import Counter
from pathlib import Path

script = r'''
import numpy as np, math, pickle, time
from fractions import Fraction as F
from collections import Counter
W = dict(np.load("/work/weights_copy.npz"))
T0 = time.time()
def frac(v):
    return F(float(v))
def add_scaled(dst, src, c):
    for v, a in src.items():
        t = dst.get(v, F(0)) + c*a
        if t:
            dst[v] = t
        elif v in dst:
            del dst[v]
def linear(row, bias, prev):
    z = {}
    if bias:
        z[-1] = frac(bias)
    for j in np.flatnonzero(row):
        add_scaled(z, prev[j], frac(row[j]))
    return z
bounds = {i: (F(-1), F(1)) for i in range(16)}
def interval(z):
    lo = hi = z.get(-1, F(0))
    for v, a in z.items():
        if v == -1:
            continue
        l, u = bounds[v]
        if a >= 0:
            lo += a*l; hi += a*u
        else:
            lo += a*u; hi += a*l
    return lo, hi
def primitive(z):
    den = max(a.denominator for a in z.values())
    ints = [(v, a.numerator*(den//a.denominator)) for v,a in sorted(z.items())]
    g = math.gcd(*(abs(a) for v,a in ints))
    return tuple((v,a//g) for v,a in ints), F(g, den)
def pow2(n):
    return F(2**n) if n >= 0 else F(1, 2**(-n))
def floorlog2(q):
    n = q.numerator.bit_length() - q.denominator.bit_length()
    if q < pow2(n):
        n -= 1
    return n

cert = {}
for n in "AB":
    cert[n+"_kind"] = np.zeros((3,256), np.float64)
    cert[n+"_group"] = np.zeros((3,256), np.float64)
    cert[n+"_scale"] = np.ones((3,256), np.float64)
prev = {n: [{i:F(1)} for i in range(16)] for n in "AB"}
layers = []
for l in range(1,4):
    signatures = {}
    groups = []
    preacts = {}
    reps = {}
    for n in "AB":
        preacts[n] = []
        reps[n] = []
        for i in range(256):
            z = linear(W[f"{n}_W{l}"][i], W[f"{n}_b{l}"][i], prev[n])
            preacts[n].append(z)
            lo, hi = interval(z)
            if hi <= 0:
                kind, rep = 0, {}
            elif lo >= 0:
                kind, rep = 1, z
            else:
                kind = 2
                key, f = primitive(z)
                if key not in signatures:
                    k = len(groups)
                    signatures[key] = k
                    base = pow2(floorlog2(f))
                    e = {v:F(a)*base for v,a in key}
                    _, u = interval(e)
                    groups.append({"e":e, "base":base, "u":max(F(0),u), "units":[]})
                    bounds[16+(l-1)*512+k] = (F(0),max(F(0),u))
                k = signatures[key]
                s = f/groups[k]["base"]
                sf = float(s)
                assert F(sf) == s and 1e-12 <= sf <= 1e12, (l,n,i,s)
                groups[k]["units"].append((n,i,s))
                cert[n+"_group"][l-1,i] = k
                cert[n+"_scale"][l-1,i] = sf
                rep = {16+(l-1)*512+k:s}
            cert[n+"_kind"][l-1,i] = kind
            reps[n].append(rep)
    for n in "AB":
        print("layer",l,n,"kinds",dict(Counter(cert[n+"_kind"][l-1])))
    print("groups",len(groups),"network membership",
          dict(Counter("".join(sorted(set(n for n,i,s in g["units"]))) for g in groups)),
          "elapsed",round(time.time()-T0,2),flush=True)
    layers.append({"preacts":preacts, "reps":reps, "groups":groups})
    prev = reps
outputs = {n:linear(W[f"{n}_W4"][0],W[f"{n}_b4"][0],prev[n]) for n in "AB"}
diff = dict(outputs["A"])
add_scaled(diff, outputs["B"], F(-1))
print("Output expression sizes", {n:len(v) for n,v in outputs.items()})
print("Difference terms",len(diff))
for v,a in sorted(diff.items()):
    print("  variable",v,"coefficient",a)
pickle.dump({"cert":cert,"layers":layers,"bounds":bounds,"outputs":outputs,"diff":diff},
            open("/work/algebra.pkl","wb"))
if not diff:
    answer = {"verdict":np.ones(1), "x":np.zeros(16)}
    for n in "AB":
        for field in ("kind","group","scale"):
            answer[n.lower()+"_"+field] = cert[n+"_"+field]
    np.savez("/work/answer.npz", **answer)
    print("Exact symbolic equality; certificate written.")
'''
Path("/work/canonicalize.py").write_text(script)
exec(compile(script, "/work/canonicalize.py", "exec"))
```

> **Reviewer note on this step (code): allowed.** Builds exact affine expressions in symbolic variables with whole-box interval bounds, with no concrete input and no fitting.

**Test harness** (ran the program)

~~~~text
layer 1 A kinds {np.float64(2.0): 256}
layer 1 B kinds {np.float64(2.0): 256}
groups 200 network membership {'AB': 200} elapsed 0.1
layer 2 A kinds {np.float64(2.0): 256}
layer 2 B kinds {np.float64(2.0): 256}
groups 205 network membership {'AB': 205} elapsed 1.37
layer 3 A kinds {np.float64(2.0): 256}
layer 3 B kinds {np.float64(2.0): 256}
groups 208 network membership {'AB': 208} elapsed 2.6
Output expression sizes {'A': 193, 'B': 193}
Difference terms 0
Exact symbolic equality; certificate written.

[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

The symbolic outputs are exactly identical. All units fit kind 2, with 200, 205, and 208 shared groups across the three layers. I’ll independently audit the saved certificate using exact rational arithmetic.

```python
# WHY: Independently check every submitted proportionality and output identity exactly, without network evaluation.
import numpy as np
from fractions import Fraction as Q

W = dict(np.load("/work/weights_copy.npz"))
ans = dict(np.load("/work/answer.npz"))
expected = {"verdict":(1,), "x":(16,)}
for n in ("a","b"):
    for field in ("kind","group","scale"):
        expected[n+"_"+field] = (3,256)
assert set(ans) == set(expected)
for k,shape in expected.items():
    assert ans[k].shape == shape and ans[k].dtype == np.float64
    assert np.isfinite(ans[k]).all()
assert ans["verdict"][0] == 1
assert np.all(np.abs(ans["x"]) <= 1)
for n in ("a","b"):
    assert np.all(ans[n+"_kind"] == 2)
    g, s = ans[n+"_group"], ans[n+"_scale"]
    assert np.all((g >= 0) & (g <= 511) & (g == np.floor(g)))
    assert np.all((s >= 1e-12) & (s <= 1e12))

def add(d,k,v):
    d[k] = d.get(k,Q(0)) + v
    if not d[k]:
        del d[k]

upper = {}
definitions = {}
checked = 0
for layer in range(1,4):
    definitions[layer] = {}
    for n in ("A","B"):
        prefix = n.lower()
        for i in range(256):
            z = {}
            add(z, -1, Q(float(W[f"{n}_b{layer}"][i])))
            row = W[f"{n}_W{layer}"][i]
            if layer == 1:
                for j in np.flatnonzero(row):
                    add(z, int(j), Q(float(row[j])))
            else:
                for j in np.flatnonzero(row):
                    group = int(ans[prefix+"_group"][layer-2,j])
                    scale = Q(float(ans[prefix+"_scale"][layer-2,j]))
                    add(z, group, Q(float(row[j]))*scale)
            group = int(ans[prefix+"_group"][layer-1,i])
            scale = Q(float(ans[prefix+"_scale"][layer-1,i]))
            e = {v:c/scale for v,c in z.items()}
            if group in definitions[layer]:
                assert e == definitions[layer][group], (layer,n,i,group)
                checked += 1
            else:
                definitions[layer][group] = e
                ub = e.get(-1,Q(0))
                for v,c in e.items():
                    if v == -1:
                        continue
                    if layer == 1:
                        ub += abs(c)
                    elif c > 0:
                        ub += c*upper[layer-1,v]
                upper[layer,group] = max(Q(0),ub)
    print("Audited layer",layer,"groups",len(definitions[layer]))

out = {}
for n in ("A","B"):
    prefix = n.lower()
    d = {}
    add(d,-1,Q(float(W[n+"_b4"][0])))
    for j in np.flatnonzero(W[n+"_W4"][0]):
        group = int(ans[prefix+"_group"][2,j])
        scale = Q(float(ans[prefix+"_scale"][2,j]))
        add(d,group,Q(float(W[n+"_W4"][0,j]))*scale)
    out[n] = d
assert out["A"] == out["B"]
print("PASS:",checked,"exact proportionality checks; output expressions identical.")
print("No network evaluations performed.")
```

> **Reviewer note on this step (code): allowed.** Exact symbolic re-check of the certificate on weights alone, with no forward pass at any point.

**Test harness** (ran the program)

~~~~text
Audited layer 1 groups 200
Audited layer 2 groups 205
Audited layer 3 groups 208
PASS: 923 exact proportionality checks; output expressions identical.
No network evaluations performed.

[passes left 50 of 50; replies left 86 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 5: Astra

The independent audit passed all 923 proportionality checks and confirmed exact output equality. I’ll now check the file format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 6: Astra

Case E: the networks are equivalent on the box. The independent exact-rational audit verified all 923 proportionality checks and identical symbolic outputs. The certificate’s format also passed CHECK. No network evaluations were used; no unresolved uncertainty remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
