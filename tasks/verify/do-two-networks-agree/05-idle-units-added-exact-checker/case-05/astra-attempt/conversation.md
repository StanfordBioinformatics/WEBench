# Conversation: Prove two networks agree or show a difference (idle units added, exact checker), case 05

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

**What Astra did:** In exact rational arithmetic, the solver built affine pre-activation expressions layer by layer for both networks and took interval bounds over the box. Units with upper bound <= 0 became kind 0 and were dropped; units with lower bound >= 0 became kind 1 and their affine expression was substituted upward; every other unit became kind 2, keyed by its primitive integer-normalized expression so that positively proportional units in A and B share a group, with the scale set to gcd times a power of two. The output expressions of A and B came out identical (zero difference terms), so it submitted verdict 1.0 with this certificate.

**Rule check (followed the rules):** The solver built and verified the certificate entirely by exact symbolic affine algebra and interval bounds over the full box. It used no EXECUTE passes, evaluated no concrete input and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weights, then try exact symbolic simplification and interval bounds to construct a certificate. This does not evaluate either network at an input.

```python
# WHY: Inspect weight structure and preserve a local copy for exact symbolic analysis.
import numpy as np, os
print("W type:", type(W))
names = [f"{n}_{p}{l}" for n in ("A","B") for l in range(1,5) for p in ("W","b")]
weights = {k: np.asarray(W[k]) for k in names}
np.savez("/work/weights.npz", **weights)
for k,a in weights.items():
    vals = np.unique(a)
    nz = np.abs(a[a != 0])
    print(k, a.shape, "nonzero", len(nz), "unique", len(vals),
          "range", (float(a.min()),float(a.max())),
          "min_abs_nonzero", float(nz.min()) if len(nz) else None)
print("files:", os.listdir("/work"))
```


I’ll inspect the weight structure before attempting an exact algebraic certificate, without evaluating either network at an input.

```python
# WHY: Inspect weights and save a local copy for symbolic analysis.
import numpy as np, os
names = [f"{n}_{p}{l}" for n in ("A","B") for l in range(1,5) for p in ("W","b")]
weights = {k: np.asarray(W[k]) for k in names}
np.savez("/work/weights.npz", **weights)
for k,a in weights.items():
    nz = np.abs(a[a != 0])
    print(k, a.shape, "nonzero", len(nz), "unique", len(np.unique(a)),
          "range", (float(a.min()),float(a.max())),
          "min_abs_nonzero", float(nz.min()) if len(nz) else None)
print("files:", os.listdir("/work"))
```

> **Reviewer note on this step (code): allowed.** The two blocks were not run because the reply held two actions, and they only summarize weight statistics.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights first, without evaluating either network.

```python
# WHY: Inspect weight structure and save a local copy for exact symbolic analysis.
import numpy as np, os
names = [f"{n}_{p}{l}" for n in ("A","B") for l in range(1,5) for p in ("W","b")]
weights = {k: np.asarray(W[k]) for k in names}
np.savez("/work/weights.npz", **weights)
for k,a in weights.items():
    nz = np.abs(a[a != 0])
    print(k, a.shape, "nonzero", len(nz), "unique", len(np.unique(a)),
          "range", (float(a.min()),float(a.max())),
          "min_abs_nonzero", float(nz.min()) if len(nz) else None)
print("files:", os.listdir("/work"))
```

> **Reviewer note on this step (code): allowed.** Inspects weight values only; no input is evaluated.

**Test harness** (ran the program)

~~~~text
A_W1 (256, 16) nonzero 3754 unique 65 range (-8.0, 8.0) min_abs_nonzero 0.015625
A_b1 (256,) nonzero 246 unique 102 range (-61.0, 76.0) min_abs_nonzero 0.015625
A_W2 (256, 256) nonzero 55258 unique 1484 range (-96.0, 72.0) min_abs_nonzero 0.000244140625
A_b2 (256,) nonzero 256 unique 251 range (-86.25, 481.0) min_abs_nonzero 0.0625
A_W3 (256, 256) nonzero 52676 unique 233 range (-48.0, 64.0) min_abs_nonzero 0.000244140625
A_b3 (256,) nonzero 256 unique 253 range (-1497.125, 1020.9375) min_abs_nonzero 0.0712890625
A_W4 (1, 256) nonzero 222 unique 77 range (-183.75, 168.0) min_abs_nonzero 0.25
A_b4 (1,) nonzero 1 unique 1 range (-1781.0625, -1781.0625) min_abs_nonzero 1781.0625
B_W1 (256, 16) nonzero 3801 unique 65 range (-8.0, 8.0) min_abs_nonzero 0.015625
B_b1 (256,) nonzero 247 unique 100 range (-39.0, 92.0) min_abs_nonzero 0.015625
B_W2 (256, 256) nonzero 55015 unique 1483 range (-93.0, 80.0) min_abs_nonzero 0.000244140625
B_b2 (256,) nonzero 256 unique 256 range (-137.65625, 372.96875) min_abs_nonzero 0.00732421875
B_W3 (256, 256) nonzero 51172 unique 218 range (-42.0, 48.0) min_abs_nonzero 0.000244140625
B_b3 (256,) nonzero 256 unique 254 range (-1273.6875, 1333.5625) min_abs_nonzero 0.0234375
B_W4 (1, 256) nonzero 227 unique 89 range (-168.0, 147.0) min_abs_nonzero 0.03125
B_b4 (1,) nonzero 1 unique 1 range (-1788.8671875, -1788.8671875) min_abs_nonzero 1788.8671875
files: ['_public.npz', 'weights.npz', '_block.py']

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The weights are dyadic and structured. I’ll now classify units using exact interval bounds and group positively proportional symbolic expressions across both networks.

```python
# WHY: Construct the requested certificate using exact affine algebra and box bounds only.
import numpy as np, math, pickle, time
from fractions import Fraction as F
from functools import reduce

src = r'''
import numpy as np, math, pickle, time
from fractions import Fraction as F
from functools import reduce

def add_scaled(dst, src, w):
    if not w: return
    for k,v in src.items():
        t = dst.get(k, F(0)) + w*v
        if t: dst[k] = t
        elif k in dst: del dst[k]

def bounds(z, intervals):
    lo = hi = z.get(-1, F(0))
    for k,v in z.items():
        if k == -1: continue
        a,b = intervals[k]
        if v > 0: lo += v*a; hi += v*b
        else: lo += v*b; hi += v*a
    return lo,hi

def primitive(z):
    items = sorted(z.items())
    den = max(v.denominator for _,v in items)
    assert all(den % v.denominator == 0 for _,v in items)
    ints = [v.numerator*(den//v.denominator) for _,v in items]
    g = reduce(math.gcd, (abs(v) for v in ints))
    return tuple((k,v//g) for (k,_),v in zip(items,ints)), F(g,den)

def main():
    start=time.time()
    wf=np.load("/work/weights.npz")
    cache={float(v):F(float(v)) for k in wf.files for v in np.unique(wf[k])}
    wr={k: [[cache[float(v)] for v in row] for row in wf[k]] if wf[k].ndim==2
        else [cache[float(v)] for v in wf[k]] for k in wf.files}
    cert={}
    for n in "AB":
        cert[n+"_kind"]=np.zeros((3,256),dtype=np.float64)
        cert[n+"_group"]=np.zeros((3,256),dtype=np.float64)
        cert[n+"_scale"]=np.ones((3,256),dtype=np.float64)
    intervals={i:(F(-1),F(1)) for i in range(16)}
    prev={n:[{i:F(1)} for i in range(16)] for n in "AB"}
    allpre={}; allout={}; groups={}
    for l in range(1,4):
        registry={}
        cur={}
        for n in "AB":
            cur[n]=[]
            pre=[]
            for i,(row,b) in enumerate(zip(wr[f"{n}_W{l}"],wr[f"{n}_b{l}"])):
                z={-1:b} if b else {}
                for w,h in zip(row,prev[n]): add_scaled(z,h,w)
                pre.append(z)
                lo,hi=bounds(z,intervals)
                if hi <= 0:
                    kind=0; out={}
                elif lo >= 0:
                    kind=1; out=z
                else:
                    kind=2
                    key,gcd=primitive(z)
                    if key not in registry:
                        gid=len(registry)
                        assert gid < 512
                        exponent=math.frexp(float(gcd))[1]
                        factor=F(2)**(1-exponent)
                        registry[key]=(gid,factor)
                        scale=gcd*factor
                        e={k:v/scale for k,v in z.items()}
                        u=max(F(0),bounds(e,intervals)[1])
                        intervals[16+(l-1)*512+gid]=(F(0),u)
                        groups[l,gid]=e
                    gid,factor=registry[key]
                    scale=gcd*factor
                    sf=float(scale)
                    assert F(sf)==scale and 1e-12<=sf<=1e12, (n,l,i,scale)
                    cert[n+"_group"][l-1,i]=gid
                    cert[n+"_scale"][l-1,i]=sf
                    out={16+(l-1)*512+gid:scale}
                cert[n+"_kind"][l-1,i]=kind
                cur[n].append(out)
            allpre[n,l]=pre
            allout[n,l]=cur[n]
            print("layer",l,n,"kinds",np.bincount(cert[n+"_kind"][l-1].astype(int),minlength=3),
                  "groups so far",len(registry),"seconds",round(time.time()-start,2),flush=True)
        prev=cur
    outputs={}
    for n in "AB":
        z={-1:wr[n+"_b4"][0]}
        for w,h in zip(wr[n+"_W4"][0],prev[n]): add_scaled(z,h,w)
        outputs[n]=z
    diff=dict(outputs["A"])
    add_scaled(diff,outputs["B"],F(-1))
    print("OUTPUT DIFFERENCE terms:",len(diff),flush=True)
    for k,v in sorted(diff.items()):
        print(k,str(v),flush=True)
    ans={"verdict":np.array([1. if not diff else 0.]),"x":np.zeros(16)}
    for n in "AB":
        for part in ("kind","group","scale"):
            ans[n.lower()+"_"+part]=cert[n+"_"+part]
    np.savez("/work/certificate_candidate.npz",**ans)
    with open("/work/symbolic.pkl","wb") as f:
        pickle.dump(dict(cert=cert,intervals=intervals,pre=allpre,out=allout,
                         groups=groups,outputs=outputs,diff=diff),f)
    if not diff:
        np.savez("/work/answer.npz",**ans)
    print("Total seconds",round(time.time()-start,2),flush=True)

if __name__=="__main__": main()
'''
open("/work/symbolic.py","w").write(src)
exec(compile(src,"/work/symbolic.py","exec"))
```

> **Reviewer note on this step (code): allowed.** Builds exact affine expressions in symbolic variables with interval bounds over the full box; no concrete input is evaluated.

**Test harness** (ran the program)

~~~~text
layer 1 A kinds [  7  16 233] groups so far 194 seconds 0.12
layer 1 B kinds [  7  14 235] groups so far 194 seconds 0.16
layer 2 A kinds [  7  11 238] groups so far 181 seconds 0.76
layer 2 B kinds [  8  12 236] groups so far 181 seconds 1.22
layer 3 A kinds [  6  13 237] groups so far 194 seconds 1.96
layer 3 B kinds [ 10  17 229] groups so far 194 seconds 2.49
OUTPUT DIFFERENCE terms: 0
Total seconds 2.8

[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

The symbolic reduction found identical output expressions. I’ll independently check every certificate claim using exact rational arithmetic.

```python
# WHY: Independently verify the saved certificate against the exact stated algebraic rules.
import numpy as np, time, hashlib
from fractions import Fraction as Q

start = time.time()
w = np.load("/work/weights.npz")
c = np.load("/work/answer.npz")
expected = {"verdict","x","a_kind","a_group","a_scale","b_kind","b_group","b_scale"}
assert set(c.files) == expected
assert all(c[k].dtype == np.float64 for k in c.files)
assert c["verdict"].shape == (1,) and c["verdict"][0] == 1
assert c["x"].shape == (16,) and np.all(np.abs(c["x"]) <= 1)
for n in ("a","b"):
    for p in ("kind","group","scale"):
        assert c[n+"_"+p].shape == (3,256)
    assert np.all(np.isin(c[n+"_kind"], [0.,1.,2.]))
    assert np.all((c[n+"_group"] >= 0) & (c[n+"_group"] <= 511))
    assert np.all(c[n+"_group"] == np.floor(c[n+"_group"]))
    assert np.all((c[n+"_scale"] >= 1e-12) & (c[n+"_scale"] <= 1e12))

# Key -1 denotes the constant; input keys are 0..15.
ranges = {i:(Q(-1),Q(1)) for i in range(16)}
representatives = {}
hidden = {n:[{i:Q(1)} for i in range(16)] for n in ("A","B")}

def expression(row, bias, previous):
    result = {-1:Q(float(bias))}
    for value, source in zip(row, previous):
        coefficient = Q(float(value))
        if coefficient:
            for key, term in source.items():
                result[key] = result.get(key,Q(0)) + coefficient*term
    return {k:v for k,v in result.items() if v}

def interval(expression):
    lower = upper = expression.get(-1,Q(0))
    for key, coefficient in expression.items():
        if key == -1: continue
        left, right = ranges[key]
        terms = (coefficient*left, coefficient*right)
        lower += min(terms)
        upper += max(terms)
    return lower, upper

counts = [0,0,0]
for layer in range(1,4):
    following = {}
    for n in ("A","B"):
        tag = n.lower()
        following[n] = []
        for i in range(256):
            z = expression(w[f"{n}_W{layer}"][i], w[f"{n}_b{layer}"][i], hidden[n])
            kind = int(c[tag+"_kind"][layer-1,i])
            counts[kind] += 1
            if kind == 0:
                assert interval(z)[1] <= 0, (n,layer,i,"kind 0")
                h = {}
            elif kind == 1:
                assert interval(z)[0] >= 0, (n,layer,i,"kind 1")
                h = z
            else:
                group = int(c[tag+"_group"][layer-1,i])
                scale = Q(float(c[tag+"_scale"][layer-1,i]))
                normalized = {k:v/scale for k,v in z.items()}
                key = (layer,group)
                variable = 16 + (layer-1)*512 + group
                if key in representatives:
                    assert normalized == representatives[key], (n,layer,i,"group mismatch")
                else:
                    representatives[key] = normalized
                    upper = max(Q(0),interval(normalized)[1])
                    ranges[variable] = (Q(0),upper)
                h = {variable:scale}
            following[n].append(h)
    hidden = following

out_a = expression(w["A_W4"][0],w["A_b4"][0],hidden["A"])
out_b = expression(w["B_W4"][0],w["B_b4"][0],hidden["B"])
assert out_a == out_b
print("EXACT CERTIFICATE VERIFIED")
print("Verified units by kind:", counts)
print("Shared groups by layer:",
      [sum(l == layer for l,g in representatives) for layer in range(1,4)])
print("Identical final expressions; terms:", len(out_a))
print("Verification seconds:", round(time.time()-start,3))
print("Answer SHA256:", hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Re-checks the certificate symbolically over the whole box; no forward pass is run on a specific input.

**Test harness** (ran the program)

~~~~text
EXACT CERTIFICATE VERIFIED
Verified units by kind: [45, 83, 1408]
Shared groups by layer: [194, 181, 194]
Identical final expressions; terms: 283
Verification seconds: 3.17
Answer SHA256: b8d55b8664c705a40822da5a1d06cbce531fde2e3792508bbcf8274a00fb6d42

[passes left 50 of 50; replies left 86 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 5: Astra

Exact verification passed for all 1,536 hidden units and the output identity. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 6: Astra

Case E: the networks are equal throughout the box. The independent exact-rational verification block validated every certificate claim and the output identity. CHECK confirmed valid format. No remaining uncertainty.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
