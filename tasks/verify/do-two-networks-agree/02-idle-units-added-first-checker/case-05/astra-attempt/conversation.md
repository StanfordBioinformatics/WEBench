# Conversation: Prove two networks agree or show a difference (idle units added, first checker), case 05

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

**What Astra did:** The solver propagated affine expressions layer by layer for both networks. It used interval bounds over the box to mark units as dead (kind 0) or always active (kind 1, expression passed upward), and grouped unstable units across A and B by matching normalized, proportional affine expressions with power-of-two scales. It found identical output expressions, giving case E, then re-audited the whole certificate in exact rational arithmetic before submitting.

**Rule check (followed the rules):** The solver built and audited the equivalence certificate with symbolic affine propagation and box interval bounds only. It used no EXECUTE passes, ran no network on concrete inputs and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then try the prescribed layer-by-layer algebraic certificate without evaluating the networks.

```python
# WHY: Inspect weight structure and first-layer bounds over the entire box.
import numpy as np
print(type(W), list(W.keys()))
for name in sorted(W):
    a = W[name]
    print(name, a.shape, "nonzero", np.count_nonzero(a),
          "range", (float(a.min()), float(a.max())))
for n in ("A", "B"):
    w, b = W[n+"_W1"], W[n+"_b1"]
    r = np.abs(w).sum(axis=1)
    lo, hi = b-r, b+r
    print(n, "layer1 inactive", np.sum(hi <= 0), "active", np.sum(lo >= 0),
          "unstable", np.sum((lo < 0) & (hi > 0)))
```

> **Reviewer note on this step (code): allowed.** Weight statistics and layer-1 interval bounds over the whole box [-1,1]^16; no specific input is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A_W1 (256, 16) nonzero 3754 range (-8.0, 8.0)
A_W2 (256, 256) nonzero 55258 range (-96.0, 72.0)
A_W3 (256, 256) nonzero 52676 range (-48.0, 64.0)
A_W4 (1, 256) nonzero 222 range (-183.75, 168.0)
A_b1 (256,) nonzero 246 range (-61.0, 76.0)
A_b2 (256,) nonzero 256 range (-86.25, 481.0)
A_b3 (256,) nonzero 256 range (-1497.125, 1020.9375)
A_b4 (1,) nonzero 1 range (-1781.0625, -1781.0625)
B_W1 (256, 16) nonzero 3801 range (-8.0, 8.0)
B_W2 (256, 256) nonzero 55015 range (-93.0, 80.0)
B_W3 (256, 256) nonzero 51172 range (-42.0, 48.0)
B_W4 (1, 256) nonzero 227 range (-168.0, 147.0)
B_b1 (256,) nonzero 247 range (-39.0, 92.0)
B_b2 (256,) nonzero 256 range (-137.65625, 372.96875)
B_b3 (256,) nonzero 256 range (-1273.6875, 1333.5625)
B_b4 (1,) nonzero 1 range (-1788.8671875, -1788.8671875)
A layer1 inactive 7 active 16 unstable 233
B layer1 inactive 7 active 14 unstable 235

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll collapse units whose signs are certified by interval bounds and group the remaining units by proportional affine expressions.

```python
# WHY: Construct and check a symbolic equivalence certificate using only affine algebra and box bounds.
import numpy as np
np.savez("/work/weights.npz", **W)
code = r'''
import numpy as np
D = 17 + 3*512

def build(W, verbose=True):
    lower, upper = np.zeros(D), np.zeros(D)
    lower[0] = upper[0] = 1.0
    lower[1:17], upper[1:17] = -1.0, 1.0
    prev = {n: np.eye(D)[1:17] for n in ("A","B")}
    kinds = {n: np.zeros((3,256)) for n in ("A","B")}
    groups = {n: np.zeros((3,256)) for n in ("A","B")}
    scales = {n: np.ones((3,256)) for n in ("A","B")}
    records = []
    for l in range(1,4):
        refs, pivots, norms, owners = [], [], [], []
        out = {}
        pres, los, his = {}, {}, {}
        for n in ("A","B"):
            pre = W[f"{n}_W{l}"] @ prev[n]
            pre[:,0] += W[f"{n}_b{l}"]
            lo = np.maximum(pre,0) @ lower + np.minimum(pre,0) @ upper
            hi = np.maximum(pre,0) @ upper + np.minimum(pre,0) @ lower
            pres[n], los[n], his[n] = pre, lo, hi
            out[n] = np.zeros((256,D))
            for i,e in enumerate(pre):
                if hi[i] <= 0:
                    continue
                if lo[i] >= 0:
                    kinds[n][l-1,i] = 1
                    out[n][i] = e
                    continue
                kinds[n][l-1,i] = 2
                mag = np.max(np.abs(e))
                norm = e/mag
                match = None
                if norms:
                    diffs = np.max(np.abs(np.asarray(norms)-norm),axis=1)
                    candidates = np.flatnonzero(diffs < 1e-12)
                    for k in candidates:
                        s = e[pivots[k]]/refs[k][pivots[k]]
                        if s > 0 and np.max(np.abs(e/s-refs[k])) <= 1e-12*(1+np.max(np.abs(refs[k]))):
                            match = int(k)
                            break
                if match is None:
                    match = len(refs)
                    if match >= 512:
                        raise RuntimeError("Too many groups")
                    s = 2.0**np.floor(np.log2(mag))
                    ref = e/s
                    refs.append(ref.copy())
                    norms.append(norm.copy())
                    pivots.append(int(np.argmax(np.abs(e))))
                    owners.append((n,i))
                    upper[17+(l-1)*512+match] = max(0,hi[i]/s)
                groups[n][l-1,i] = match
                scales[n][l-1,i] = s
                out[n][i,17+(l-1)*512+match] = s
            if verbose:
                print("layer",l,n,"kinds",np.bincount(kinds[n][l-1].astype(int),minlength=3),
                      "groups so far",len(refs))
        records.append(dict(refs=np.asarray(refs),owners=owners,pres=pres,los=los,his=his))
        prev=out
    ys={}
    for n in ("A","B"):
        ys[n]=(W[n+"_W4"]@prev[n])[0]
        ys[n][0]+=W[n+"_b4"][0]
    diff=ys["A"]-ys["B"]
    tol=1e-9*(1+np.max(np.abs(ys["A"])))
    if verbose:
        ids=np.flatnonzero(np.abs(diff)>tol)
        print("Output reference magnitude",np.max(np.abs(ys["A"])),"tolerance",tol)
        print("Output difference max",np.max(np.abs(diff)),"nonmatching coefficients",len(ids))
        print("Differences",[(int(j),float(diff[j])) for j in ids[:80]])
    return kinds,groups,scales,records,lower,upper,ys

if __name__=="__main__":
    import pickle
    W=dict(np.load("/work/weights.npz"))
    result=build(W)
    with open("/work/symbolic.pkl","wb") as f: pickle.dump(result,f)
    k,g,s,*_=result
    np.savez("/work/answer.npz",verdict=np.ones(1),x=np.zeros(16),
             a_kind=k["A"],a_group=g["A"],a_scale=s["A"],
             b_kind=k["B"],b_group=g["B"],b_scale=s["B"])
'''
open("/work/build_certificate.py","w").write(code)
exec(compile(code,"/work/build_certificate.py","exec"))
```

> **Reviewer note on this step (code): allowed.** Propagates affine expressions symbolically, bounds them over the full box and groups proportional rows; it never computes outputs at a concrete input and fits nothing to behavior.

**Test harness** (ran the program)

~~~~text
layer 1 A kinds [  7  16 233] groups so far 194
layer 1 B kinds [  7  14 235] groups so far 194
layer 2 A kinds [  7  11 238] groups so far 181
layer 2 B kinds [  8  12 236] groups so far 181
layer 3 A kinds [  6  13 237] groups so far 194
layer 3 B kinds [ 10  17 229] groups so far 194
Output reference magnitude 441.0 tolerance 4.42e-07
Output difference max 0.0 nonmatching coefficients 0
Differences []

[passes left 50 of 50; replies left 88 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 3: Astra

The construction gives identical symbolic output expressions. I’ll independently verify every certificate claim using exact rational arithmetic.

```python
# WHY: Audit the saved certificate with exact rational affine algebra, not network evaluation.
import numpy as np
from fractions import Fraction as F

W = dict(np.load("/work/weights.npz"))
C = dict(np.load("/work/answer.npz"))
def rational(v):
    return F.from_float(float(v))
def add_scaled(dst, src, scale):
    if not scale:
        return
    for j,v in src.items():
        q = dst.get(j,F(0)) + scale*v
        if q:
            dst[j] = q
        else:
            dst.pop(j,None)
def affine(row, bias, prev):
    result = {}
    if bias:
        result[0] = rational(bias)
    for w,e in zip(row,prev):
        if w:
            add_scaled(result,e,rational(w))
    return result
# Index 0 denotes the constant; 1..16 are input variables.
bounds = {0:(F(1),F(1))}
bounds.update({j:(F(-1),F(1)) for j in range(1,17)})
def interval(e):
    lo,hi=F(0),F(0)
    for j,v in e.items():
        l,u=bounds[j]
        if v >= 0:
            lo+=v*l; hi+=v*u
        else:
            lo+=v*u; hi+=v*l
    return lo,hi

prev={n:[{j:F(1)} for j in range(1,17)] for n in ("A","B")}
total_matches=0
for l in range(1,4):
    refs={}
    current={}
    counts={0:0,1:0,2:0}
    zero_margins=[]
    active_margins=[]
    for n in ("A","B"):
        p=n.lower()
        current[n]=[]
        for i,(row,bias) in enumerate(zip(W[f"{n}_W{l}"],W[f"{n}_b{l}"])):
            pre=affine(row,bias,prev[n])
            kind=int(C[p+"_kind"][l-1,i])
            counts[kind]+=1
            lo,hi=interval(pre)
            if kind==0:
                assert hi <= 0, (l,n,i,"inactive",hi)
                zero_margins.append(-hi)
                out={}
            elif kind==1:
                assert lo >= 0, (l,n,i,"active",lo)
                active_margins.append(lo)
                out=pre
            else:
                k=int(C[p+"_group"][l-1,i])
                s=rational(C[p+"_scale"][l-1,i])
                assert s > 0
                ref={j:v/s for j,v in pre.items()}
                var=17+(l-1)*512+k
                if k not in refs:
                    refs[k]=ref
                    _,u=interval(ref)
                    bounds[var]=(F(0),max(F(0),u))
                else:
                    assert ref==refs[k],(l,n,i,"nonidentical group",k)
                    total_matches+=1
                out={var:s}
            current[n].append(out)
    print("Exact layer",l,"passed; kinds",counts,"groups",len(refs),
          "minimum inactive margin",float(min(zero_margins)),
          "minimum active margin",float(min(active_margins)))
    prev=current

ys={n:affine(W[n+"_W4"][0],W[n+"_b4"][0],prev[n]) for n in ("A","B")}
assert ys["A"]==ys["B"], "Outputs are not exactly identical"
print("Exact proportional-group matches verified:",total_matches)
print("Exact output equality verified;",len(ys["A"]),"nonzero affine terms.")
print("Saved keys:",sorted(C))
open("/work/exact_audit.txt","w").write(
    "All sign bounds, all group identities, and output equality verified with exact Fractions.\n")
```

> **Reviewer note on this step (code): allowed.** Re-checks the certificate with exact rational affine algebra and interval bounds over the box, with no forward pass on a specific point.

**Test harness** (ran the program)

~~~~text
Exact layer 1 passed; kinds {0: 14, 1: 30, 2: 468} groups 194 minimum inactive margin 0.015625 minimum active margin 0.015625
Exact layer 2 passed; kinds {0: 15, 1: 23, 2: 474} groups 181 minimum inactive margin 0.03125 minimum active margin 0.025390625
Exact layer 3 passed; kinds {0: 16, 1: 30, 2: 466} groups 194 minimum inactive margin 0.0419921875 minimum active margin 0.04248046875
Exact proportional-group matches verified: 839
Exact output equality verified; 283 nonzero affine terms.
Saved keys: ['a_group', 'a_kind', 'a_scale', 'b_group', 'b_kind', 'b_scale', 'verdict', 'x']

[passes left 50 of 50; replies left 87 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 4: Astra

The exact audit verified all sign bounds, all group identities, and output equality. I’ll now check the required file format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 5: Astra

Case E: the networks are equal on the entire box. The exact-rational audit verified every certificate claim and identical output expressions. CHECK passed. No network evaluations were used; no uncertainty remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
