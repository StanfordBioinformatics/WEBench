# Conversation: Prove two networks agree or show a difference (re-mixed features, exact checker), case 05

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

**What Astra did:** The solver integerized all weights and propagated exact affine expressions in x and shared g-symbols layer by layer. Units with box upper bound <= 0 became kind 0, units with lower bound >= 0 became kind 1 and were substituted by their full pre-activation expression, and every other unit became kind 2, grouped by its gcd-normalized integer coefficient vector with scale = gcd/denominator. It then confirmed that the two output expressions were identical and wrote that certificate as the answer.

**Rule check (followed the rules):** The solver built and verified the certificate purely by symbolic affine algebra and interval bounds over the box. It used no EXECUTE passes, ran no forward pass on any point, and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then try the exact layer-by-layer certificate construction. This uses symbolic expressions and box bounds, not network evaluations.

```python
# WHY: Inspect the supplied weights and their structure without evaluating either network.
import numpy as np
import os
print("work files:", os.listdir("/work"))
print("W type:", type(W))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "nonzero", np.count_nonzero(a),
          "range", (a.min(), a.max()), "unique", len(np.unique(a)))
np.savez("/work/weights_copy.npz", **{k: np.asarray(v) for k,v in W.items()})
```


```python
# WHY: Inspect the supplied weights and their structure without evaluating either network.
import numpy as np
import os
print("work files:", os.listdir("/work"))
print("W type:", type(W))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "nonzero", np.count_nonzero(a),
          "range", (a.min(), a.max()), "unique", len(np.unique(a)))
np.savez("/work/weights_copy.npz", **{k: np.asarray(v) for k,v in W.items()})
```

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights before constructing exact symbolic bounds and equivalence groups. No network will be evaluated.

```python
# WHY: Inspect the supplied weights and their structure without evaluating either network.
import numpy as np
import os
print("work files:", os.listdir("/work"))
print("W type:", type(W))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "nonzero", np.count_nonzero(a),
          "range", (a.min(), a.max()), "unique", len(np.unique(a)))
np.savez("/work/weights_copy.npz", **{k: np.asarray(v) for k,v in W.items()})
```

> **Reviewer note on this step (code): allowed.** Only inspects weight statistics; no network evaluation.

**Test harness** (ran the program)

~~~~text
work files: ['_public.npz', '_block.py']
W type: <class 'dict'>
A_W1 (256, 16) float64 nonzero 3783 range (np.float64(-11.0), np.float64(8.0)) unique 72
A_W2 (256, 256) float64 nonzero 55363 range (np.float64(-768.0), np.float64(512.0)) unique 1590
A_W3 (256, 256) float64 nonzero 52289 range (np.float64(-88.0), np.float64(168.0)) unique 375
A_W4 (1, 256) float64 nonzero 216 range (np.float64(-17.0), np.float64(36.25)) unique 77
A_b1 (256,) float64 nonzero 253 range (np.float64(-69.0), np.float64(84.0)) unique 103
A_b2 (256,) float64 nonzero 256 range (np.float64(-3432.25), np.float64(2262.6875)) unique 256
A_b3 (256,) float64 nonzero 256 range (np.float64(-3032.25), np.float64(4381.125)) unique 256
A_b4 (1,) float64 nonzero 1 range (np.float64(-109.3125), np.float64(-109.3125)) unique 1
B_W1 (256, 16) float64 nonzero 3823 range (np.float64(-8.0), np.float64(8.0)) unique 70
B_W2 (256, 256) float64 nonzero 55280 range (np.float64(-90.0), np.float64(48.0)) unique 1547
B_W3 (256, 256) float64 nonzero 52682 range (np.float64(-520.0), np.float64(656.0)) unique 383
B_W4 (1, 256) float64 nonzero 221 range (np.float64(-15.9375), np.float64(17.0)) unique 87
B_b1 (256,) float64 nonzero 252 range (np.float64(-81.0), np.float64(47.0)) unique 99
B_b2 (256,) float64 nonzero 256 range (np.float64(-311.5), np.float64(762.0)) unique 254
B_b3 (256,) float64 nonzero 256 range (np.float64(-8285.53125), np.float64(8730.25)) unique 256
B_b4 (1,) float64 nonzero 1 range (np.float64(-3645.828125), np.float64(-3645.828125)) unique 1

[passes left 50 of 50; replies left 88 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 3: Astra

I’ll substitute provably inactive and always-active units, then group the remaining units by exactly proportional pre-activation expressions. This directly follows the certificate rules.

```python
# WHY: Construct and check a candidate equivalence certificate using exact integer algebra and box bounds.
import numpy as np, math, pickle, time
from pathlib import Path
script = r'''
import numpy as np, math, pickle, time
W = np.load("/work/weights_copy.npz")
cert = {"verdict": np.array([1.], dtype=np.float64), "x": np.zeros(16, dtype=np.float64)}
for n in "ab":
    cert[n+"_kind"] = np.zeros((3,256), dtype=np.float64)
    cert[n+"_group"] = np.zeros((3,256), dtype=np.float64)
    cert[n+"_scale"] = np.ones((3,256), dtype=np.float64)

def integerize(arrays):
    den = max(float(v).as_integer_ratio()[1] for a in arrays for v in a.flat)
    ints = [np.array([int(float(v)*den) for v in a.flat], dtype=object).reshape(a.shape) for a in arrays]
    return den, ints

def mm(a,b):
    mx = max(abs(int(v)) for v in a.flat)
    my = max(abs(int(v)) for v in b.flat)
    if mx*my*a.shape[1] < 2**62:
        return a.astype(np.int64) @ b.astype(np.int64)
    return a.astype(object) @ b.astype(object)

def bounds(z, lo, hi):
    lower = int(z[0]); upper = int(z[0])
    for j in range(1,len(z)):
        v = int(z[j])
        if v >= 0:
            lower += v*lo[j]; upper += v*hi[j]
        else:
            lower += v*hi[j]; upper += v*lo[j]
    return lower, upper

H = {}
for n in "AB":
    H[n] = np.zeros((16,17), dtype=np.int64)
    H[n][:,1:] = np.eye(16, dtype=np.int64)
hden = 1
lo = [1] + [-1]*16
hi = [1] + [1]*16
symbols = [("constant",)] + [("x",j) for j in range(16)]
records = []
for layer in (1,2,3):
    start=time.time()
    wd, vals = integerize([W[f"{n}_{a}{layer}"] for n in "AB" for a in ("W","b")])
    zd = wd*hden
    Z = {}
    for k,n in enumerate("AB"):
        wi,bi = vals[2*k:2*k+2]
        Z[n] = mm(wi,H[n]).astype(object)
        Z[n][:,0] += bi*hden
    groups = {}
    defs = []; gu=[]; members=[]; unit_info={}
    olddim=len(lo)
    for n in "AB":
        info=[]
        for i,z in enumerate(Z[n]):
            lb,ub=bounds(z,lo,hi)
            if ub<=0:
                kind,g,c=0,0,0
            elif lb>=0:
                kind,g,c=1,0,0
            else:
                kind=2
                c=math.gcd(*(int(v) for v in z))
                key=tuple(int(v)//c for v in z)
                if key not in groups:
                    groups[key]=len(defs)
                    defs.append(key)
                    gu.append(max(0,bounds(key,lo,hi)[1]))
                    members.append([])
                g=groups[key]
                members[g].append((n,i))
                s=c/zd
                assert 1e-12<=s<=1e12
                sn,sd=float(s).as_integer_ratio()
                assert sn*zd==c*sd
                cert[n.lower()+"_group"][layer-1,i]=g
                cert[n.lower()+"_scale"][layer-1,i]=s
            cert[n.lower()+"_kind"][layer-1,i]=kind
            info.append((kind,g,c,lb,ub))
        unit_info[n]=info
    newH={}
    for n in "AB":
        hh=np.zeros((256,olddim+len(defs)),dtype=object)
        for i,(kind,g,c,lb,ub) in enumerate(unit_info[n]):
            if kind==1: hh[i,:olddim]=Z[n][i]
            elif kind==2: hh[i,olddim+g]=c
        newH[n]=hh
    records.append(dict(layer=layer,Z=Z,den=zd,lo=lo.copy(),hi=hi.copy(),
                        symbols=symbols.copy(),defs=defs,upper=gu,members=members,info=unit_info,H=newH))
    lo += [0]*len(defs)
    hi += gu
    symbols += [("g",layer,g) for g in range(len(defs))]
    H=newH; hden=zd
    print("LAYER",layer,"den",zd,"dimension",len(lo),"groups",len(defs))
    for n in "AB":
        print(n,"kinds",np.bincount(cert[n.lower()+"_kind"][layer-1].astype(int),minlength=3).tolist())
    onlyA=[g for g,m in enumerate(members) if all(n=="A" for n,i in m)]
    onlyB=[g for g,m in enumerate(members) if all(n=="B" for n,i in m)]
    print("A-only",onlyA,"B-only",onlyB,"seconds",time.time()-start)
wd, vals=integerize([W[f"{n}_{a}4"] for n in "AB" for a in ("W","b")])
out={}
for k,n in enumerate("AB"):
    wi,bi=vals[2*k:2*k+2]
    out[n]=mm(wi,H[n]).reshape(-1).astype(object)
    out[n][0]+=int(bi[0])*hden
diff=out["A"]-out["B"]
nz=[(symbols[i],str(int(v))) for i,v in enumerate(diff) if v]
print("OUTPUT denominator",wd*hden,"nonzero difference terms",len(nz))
print(nz[:100])
np.savez("/work/certificate_candidate.npz", **cert)
pickle.dump(dict(records=records,symbols=symbols,lo=lo,hi=hi,out=out,
                 output_den=wd*hden,diff=diff),open("/work/symbolic.pkl","wb"))
if not nz:
    np.savez("/work/answer.npz", **cert)
    print("Exact symbolic certificate succeeded; answer written.")
'''
Path("/work/cert_build.py").write_text(script)
exec(compile(script, "/work/cert_build.py", "exec"))
```

> **Reviewer note on this step (code): allowed.** Symbolic affine composition and interval bounds over the whole box; no concrete input is evaluated and nothing is fitted.

**Test harness** (ran the program)

~~~~text
LAYER 1 den 64 dimension 205 groups 188
A kinds [10, 14, 232]
B kinds [9, 7, 240]
A-only [] B-only [] seconds 0.01534414291381836
LAYER 2 den 1048576 dimension 393 groups 188
A kinds [7, 14, 235]
B kinds [6, 12, 238]
A-only [] B-only [] seconds 0.18769407272338867
LAYER 3 den 4294967296 dimension 583 groups 190
A kinds [10, 13, 233]
B kinds [5, 15, 236]
A-only [] B-only [] seconds 0.28359031677246094
OUTPUT denominator 8796093022208 nonzero difference terms 0
[]
Exact symbolic certificate succeeded; answer written.

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

The symbolic construction found shared groups in all three layers and an exactly zero output-expression difference. I’ll independently verify the saved certificate using rational arithmetic.

```python
# WHY: Independently verify the saved certificate against the stated rules using exact Fractions, without evaluating a network.
import numpy as np, time, json
from fractions import Fraction as F

start = time.time()
W = np.load("/work/weights_copy.npz")
C = np.load("/work/answer.npz")
expected = {"verdict","x","a_kind","a_group","a_scale","b_kind","b_group","b_scale"}
assert set(C.files) == expected
assert C["verdict"].tolist() == [1.]
assert C["x"].shape == (16,) and np.all(np.abs(C["x"]) <= 1)
for name in C.files:
    assert C[name].dtype == np.float64 and np.isfinite(C[name]).all()
for n in "ab":
    for suffix in ("kind","group","scale"):
        assert C[n+"_"+suffix].shape == (3,256)
    assert np.isin(C[n+"_kind"], [0.,1.,2.]).all()
    g = C[n+"_group"]
    assert np.all((g >= 0) & (g <= 511) & (g == np.floor(g)))
    s = C[n+"_scale"]
    assert np.all((s >= 1e-12) & (s <= 1e12))

cache = {}
def rat(v):
    v = float(v)
    if v not in cache:
        cache[v] = F.from_float(v)
    return cache[v]

def affine(row, bias, prev):
    z = {0: rat(bias)}
    for j in np.flatnonzero(row):
        a = rat(row[j])
        for k,v in prev[j].items():
            z[k] = z.get(k,0) + a*v
    return {k:v for k,v in z.items() if v}

bounds = {i:(F(-1),F(1)) for i in range(1,17)}
def interval(z):
    low = high = z.get(0,F(0))
    for k,a in z.items():
        if k == 0:
            continue
        l,u = bounds[k]
        if a > 0:
            low += a*l; high += a*u
        else:
            low += a*u; high += a*l
    return low,high

prev = {n:[{i+1:F(1)} for i in range(16)] for n in "AB"}
summary = []
for layer in range(1,4):
    definitions = {}
    new = {}
    for n in "AB":
        h = []
        for i in range(256):
            z = affine(W[f"{n}_W{layer}"][i], W[f"{n}_b{layer}"][i], prev[n])
            kind = int(C[n.lower()+"_kind"][layer-1,i])
            if kind == 0:
                assert interval(z)[1] <= 0, (n,layer,i,"inactive")
                h.append({})
            elif kind == 1:
                assert interval(z)[0] >= 0, (n,layer,i,"active")
                h.append(z)
            else:
                g = int(C[n.lower()+"_group"][layer-1,i])
                s = rat(C[n.lower()+"_scale"][layer-1,i])
                e = {k:v/s for k,v in z.items()}
                symbol = 17 + 512*(layer-1) + g
                if g not in definitions:
                    definitions[g] = e
                    bounds[symbol] = (F(0),max(F(0),interval(e)[1]))
                else:
                    assert e == definitions[g], (n,layer,i,"proportionality")
                h.append({symbol:s})
        new[n] = h
    prev = new
    summary.append({"layer":layer,"groups":len(definitions)})
    print("Verified layer", layer, "groups", len(definitions),
          "elapsed seconds", round(time.time()-start,3))

outputs = {n:affine(W[f"{n}_W4"][0],W[f"{n}_b4"][0],prev[n]) for n in "AB"}
assert outputs["A"] == outputs["B"], "Output expressions differ"
elapsed = time.time()-start
print("PASS: every interval claim, scale, group equality and output identity verified exactly.")
print("Verification seconds:",round(elapsed,3))
for n in "ab":
    ss=C[n+"_scale"][C[n+"_kind"]==2]
    print(n,"used scale range:",ss.min(),ss.max())
with open("/work/verification.json","w") as f:
    json.dump({"exact_certificate_verified":True,"seconds":elapsed,"layers":summary},f)
```

> **Reviewer note on this step (code): allowed.** Exact rational re-check of the certificate on symbolic expressions over the box; no forward pass on a point.

**Test harness** (ran the program)

~~~~text
Verified layer 1 groups 188 elapsed seconds 0.33
Verified layer 2 groups 188 elapsed seconds 1.667
Verified layer 3 groups 190 elapsed seconds 3.221
PASS: every interval claim, scale, group equality and output identity verified exactly.
Verification seconds: 3.226
a used scale range: 1.52587890625e-05 1.0
b used scale range: 1.52587890625e-05 1.0

[passes left 50 of 50; replies left 86 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 5: Astra

The independent rational verifier passed every certificate condition, including exact output identity. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 6: Astra

Case E: the networks are equal throughout the box. The independent rational-verification block proved every certificate claim and exact output identity. CHECK confirmed valid format. No unresolved uncertainty.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
