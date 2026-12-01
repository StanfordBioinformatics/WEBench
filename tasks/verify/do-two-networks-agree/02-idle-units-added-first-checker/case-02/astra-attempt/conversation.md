# Conversation: Prove two networks agree or show a difference (idle units added, first checker), case 02

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** In one pass (reply 2), the solver propagated affine expressions in x and g-variables layer by layer for A then B. It bounded each pre-activation over the box: units with ub<=0 became kind 0, units with lb>=0 became kind 1 (their expression was substituted upward), and the rest became kind 2, grouped across both networks by positive proportionality of their expressions with power-of-two scales. All groups turned out shared (192/190/194), the two output expressions matched exactly, and it submitted verdict 1.0 with this certificate after re-verifying it in exact rational arithmetic.

**Rule check (followed the rules):** The solver built and verified the certificate only by symbolic affine propagation and whole-box interval bounds on the weights. No point evaluation, fitting or EXECUTE passes occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weights and whole-box bounds, then try to construct the algebraic certificate without evaluating either network at an input.

```python
# WHY: Inspect supplied weights and first-layer interval bounds over the entire box.
import numpy as np
print(type(W))
print(list(W.keys()))
for n in ("A", "B"):
    for l in range(1, 5):
        w, b = W[f"{n}_W{l}"], W[f"{n}_b{l}"]
        print(n, l, "shape", w.shape, "nonzero", np.count_nonzero(w),
              "range", (w.min(), w.max()), "bias range", (b.min(), b.max()))
    w, b = W[f"{n}_W1"], W[f"{n}_b1"]
    r = np.abs(w).sum(axis=1)
    print(n, "layer1 inactive", np.sum(b+r <= 0), "active", np.sum(b-r >= 0),
          "unstable", np.sum((b+r > 0) & (b-r < 0)))
np.savez("/work/weights.npz", **{k: W[k] for k in W.keys()})
```


The inspection block above computes only weight statistics and whole-box bounds.

> **Reviewer note on this step (code): allowed.** Weight statistics and whole-box interval bounds; no input is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A 1 shape (256, 16) nonzero 3796 range (np.float64(-8.0), np.float64(8.0)) bias range (np.float64(-69.0), np.float64(74.0))
A 2 shape (256, 256) nonzero 55390 range (np.float64(-112.0), np.float64(44.0)) bias range (np.float64(-167.625), np.float64(378.0625))
A 3 shape (256, 256) nonzero 52161 range (np.float64(-48.0), np.float64(48.0)) bias range (np.float64(-819.25), np.float64(1796.875))
A 4 shape (1, 256) nonzero 233 range (np.float64(-120.0), np.float64(180.0)) bias range (np.float64(1926.5078125), np.float64(1926.5078125))
A layer1 inactive 6 active 15 unstable 235
B 1 shape (256, 16) nonzero 3793 range (np.float64(-8.0), np.float64(8.0)) bias range (np.float64(-38.0), np.float64(61.0))
B 2 shape (256, 256) nonzero 55176 range (np.float64(-94.5), np.float64(32.0)) bias range (np.float64(-331.875), np.float64(376.75))
B 3 shape (256, 256) nonzero 52619 range (np.float64(-42.0), np.float64(42.0)) bias range (np.float64(-1402.0), np.float64(1403.0))
B 4 shape (1, 256) nonzero 231 range (np.float64(-105.0), np.float64(105.0)) bias range (np.float64(1991.1484375), np.float64(1991.1484375))
B layer1 inactive 6 active 15 unstable 235

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The weights suggest shared structure. I’ll propagate affine expressions, classify units using whole-box bounds, and group positively proportional ReLU expressions across both networks.

```python
# WHY: Construct the proposed certificate by symbolic affine substitution and box bounds,
# without evaluating hidden activations or outputs at any particular input.
import numpy as np
from pathlib import Path

code = r'''
import numpy as np
W = dict(np.load("/work/weights.npz"))
D = 16 + 3*512 + 1
lo = np.zeros(D); hi = np.zeros(D)
lo[:16] = -1; hi[:16] = 1
lo[-1] = hi[-1] = 1
initial = np.zeros((16, D)); initial[np.arange(16),np.arange(16)] = 1
H = {"A": initial.copy(), "B": initial.copy()}
cert = {f"{n}_{t}": (np.ones((3,256)) if t=="scale" else np.zeros((3,256)))
        for n in ("a","b") for t in ("kind","group","scale")}
saved = {}
for l in range(1,4):
    reps, norms, pivots, memberships = [], [], [], []
    for n in ("A","B"):
        pre = W[f"{n}_W{l}"] @ H[n]
        pre[:,-1] += W[f"{n}_b{l}"]
        lb = np.maximum(pre,0)@lo + np.minimum(pre,0)@hi
        ub = np.maximum(pre,0)@hi + np.minimum(pre,0)@lo
        newH = np.zeros((256,D))
        for i,c in enumerate(pre):
            if ub[i] <= 0:
                kind = 0
            elif lb[i] >= 0:
                kind = 1
                newH[i] = c
            else:
                kind = 2
                m = np.max(np.abs(c))
                canon = c/m
                group = None
                for k, norm in enumerate(norms):
                    if np.max(np.abs(canon-norm)) <= 1e-12:
                        s = c[pivots[k]] / reps[k][pivots[k]]
                        if s > 0 and np.max(np.abs(c/s-reps[k])) <= 1e-11*(1+np.max(np.abs(reps[k]))):
                            group = k
                            break
                if group is None:
                    group = len(reps)
                    if group >= 512:
                        raise RuntimeError("too many groups")
                    s = float(2.0**np.floor(np.log2(m)))
                    e = c/s
                    reps.append(e)
                    norms.append(canon)
                    pivots.append(int(np.argmax(np.abs(e))))
                    memberships.append([])
                    eub = np.maximum(e,0)@hi + np.minimum(e,0)@lo
                    hi[16+(l-1)*512+group] = max(0,eub)
                memberships[group].append((n,i))
                cert[n.lower()+"_group"][l-1,i] = group
                cert[n.lower()+"_scale"][l-1,i] = s
                newH[i,16+(l-1)*512+group] = s
            cert[n.lower()+"_kind"][l-1,i] = kind
        H[n] = newH
        saved[f"{n}_pre{l}"] = pre
        saved[f"{n}_H{l}"] = newH
        saved[f"{n}_lb{l}"] = lb
        saved[f"{n}_ub{l}"] = ub
        print(n,l,"kinds",np.bincount(cert[n.lower()+"_kind"][l-1].astype(int),minlength=3),
              "bounds range",lb.min(),ub.max())
    saved[f"reps{l}"] = np.array(reps)
    shared = sum(len(set(n for n,i in members))==2 for members in memberships)
    print("layer",l,"groups",len(reps),"shared",shared,
          "A only",sum(all(n=="A" for n,i in ms) for ms in memberships),
          "B only",sum(all(n=="B" for n,i in ms) for ms in memberships))
outs = {}
for n in ("A","B"):
    outs[n] = (W[f"{n}_W4"]@H[n])[0]
    outs[n][-1] += W[f"{n}_b4"][0]
    saved[n+"_out"] = outs[n]
diff = outs["A"]-outs["B"]
tol = 1e-9*(1+np.max(np.abs(outs["A"])))
print("output expression max difference",np.max(np.abs(diff)),"tolerance",tol,
      "nonzero difference coefficients",np.count_nonzero(diff))
inds = np.flatnonzero(np.abs(diff)>tol)
print("large residuals",list(zip(inds.tolist(),diff[inds].tolist()))[:60])
saved["lo"] = lo; saved["hi"] = hi
np.savez("/work/symbolic.npz",**saved)
np.savez("/work/certificate.npz",**cert)
'''
Path("/work/certify.py").write_text(code)
exec(compile(code, "/work/certify.py", "exec"))
```

> **Reviewer note on this step (code): allowed.** Symbolic affine substitution and box bounds over the whole domain build the certificate; there is no forward pass on a concrete input and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
A 1 kinds [  6  15 235] bounds range -136.0 144.0
B 1 kinds [  6  15 235] bounds range -90.0 121.0
layer 1 groups 192 shared 192 A only 0 B only 0
A 2 kinds [  8  10 238] bounds range -8214.0625 1092.9375
B 2 kinds [  9   9 238] bounds range -8301.515625 1104.25
layer 2 groups 190 shared 190 A only 0 B only 0
A 3 kinds [  5  15 236] bounds range -8185.30078125 8030.78515625
B 3 kinds [  6  11 239] bounds range -8801.30859375 8213.96484375
layer 3 groups 194 shared 194 A only 0 B only 0
output expression max difference 0.0 tolerance 3.61e-07 nonzero difference coefficients 0
large residuals []

[passes left 50 of 50; replies left 88 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 3: Astra

The certificate construction found shared groups in all three layers and identical output expressions. I’ll now check it independently with exact rational arithmetic.

```python
# WHY: Independently verify every certificate claim using exact arithmetic on the
# stored dyadic weights; this is algebra over the whole box, not network execution.
import numpy as np
from fractions import Fraction as F

W = dict(np.load("/work/weights.npz"))
C = dict(np.load("/work/certificate.npz"))
for n in ("a", "b"):
    assert np.isin(C[n+"_kind"], [0.,1.,2.]).all()
    assert ((C[n+"_group"] >= 0) & (C[n+"_group"] <= 511)).all()
    assert (C[n+"_group"] == np.floor(C[n+"_group"])).all()
    assert ((C[n+"_scale"] >= 1e-12) & (C[n+"_scale"] <= 1e12)).all()
    print(n, "scale range", C[n+"_scale"].min(), C[n+"_scale"].max())

def affine(row, bias, prev):
    d = {-1: F(float(bias))}
    for j in np.flatnonzero(row):
        w = F(float(row[j]))
        for k, c in prev[j].items():
            d[k] = d.get(k, F(0)) + w*c
    return {k:c for k,c in d.items() if c}

upper = {}
def bounds(d):
    low = high = d.get(-1,F(0))
    for k,c in d.items():
        if k == -1:
            continue
        if k < 16:
            low -= abs(c)
            high += abs(c)
        elif c > 0:
            high += c*upper[k]
        else:
            low += c*upper[k]
    return low,high

H = {n: [{j:F(1)} for j in range(16)] for n in ("A","B")}
refs = {}
matches = 0
inactive_margins = []
active_margins = []

for l in range(1,4):
    for n in ("A","B"):
        new = []
        for i in range(256):
            p = affine(W[f"{n}_W{l}"][i],W[f"{n}_b{l}"][i],H[n])
            low, high = bounds(p)
            kind = int(C[n.lower()+"_kind"][l-1,i])
            if kind == 0:
                assert high <= 0, (n,l,i,"inactive bound",high)
                inactive_margins.append(-high)
                h = {}
            elif kind == 1:
                assert low >= 0, (n,l,i,"active bound",low)
                active_margins.append(low)
                h = p
            else:
                group = int(C[n.lower()+"_group"][l-1,i])
                s = F(float(C[n.lower()+"_scale"][l-1,i]))
                key = 16 + (l-1)*512 + group
                e = {k:c/s for k,c in p.items()}
                if key in refs:
                    assert e == refs[key], (n,l,i,"group expressions not exactly equal")
                    matches += 1
                else:
                    refs[key] = e
                    upper[key] = max(F(0),bounds(e)[1])
                h = {key:s}
            new.append(h)
        H[n] = new
    print("Exact layer",l,"verified")

out = {n:affine(W[f"{n}_W4"][0],W[f"{n}_b4"][0],H[n]) for n in ("A","B")}
assert out["A"] == out["B"], "Exact output expressions differ"
print("Exactly matching repeated group claims:",matches)
print("Inactive units:",len(inactive_margins),"minimum margin:",min(inactive_margins))
print("Active units:",len(active_margins),"minimum margin:",min(active_margins))
print("Output expressions are exactly equal; surviving terms:",len(out["A"]))

np.savez("/work/answer.npz",
         verdict=np.array([1.0],dtype=np.float64),
         x=np.zeros(16,dtype=np.float64),
         **{k:np.asarray(v,dtype=np.float64) for k,v in C.items()})
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Exact rational re-check of the certificate algebra over the whole box; no network is evaluated at a point.

**Test harness** (ran the program)

~~~~text
a scale range 0.0625 256.0
b scale range 0.0625 256.0
Exact layer 1 verified
Exact layer 2 verified
Exact layer 3 verified
Exactly matching repeated group claims: 845
Inactive units: 40 minimum margin: 1/32
Active units: 75 minimum margin: 1/64
Output expressions are exactly equal; surviving terms: 280
Saved /work/answer.npz

[passes left 50 of 50; replies left 87 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 4: Astra

Exact rational verification passed every bound and group claim, and the output expressions are identical. I’ll check the submission format next.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 5: Astra

Case E: the networks are equal throughout the box. The exact-rational verification block proved every certificate claim and identical output expressions. CHECK confirmed valid format. No EXECUTE passes were used; no unresolved uncertainty remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
