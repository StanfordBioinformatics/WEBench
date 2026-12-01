# Conversation: Prove two networks agree or show a difference (re-mixed features, exact checker), case 03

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

**What Astra did:** In reply 2 the solver went layer by layer. It wrote each unit's pre-activation as an exact integer affine expression over x and the earlier shared g variables, and used box interval bounds to label units kind 0 (upper bound <= 0), kind 1 (lower bound >= 0) or kind 2. Kind-1 units were replaced in the next layer by their full affine expression. Kind-2 units of both networks were grouped by their gcd-normalized integer coefficient vectors, with scale = gcd/denominator, and the solver then confirmed that the two output expressions were identical before saving verdict 1.0 with the certificate.

**Rule check (followed the rules):** The solver built and verified the certificate entirely by exact symbolic affine algebra and interval bounds over the box. It used no EXECUTE passes, ran no forward pass on a concrete input and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weights, then try exact affine simplification and interval bounds to construct the specified certificate. This does not evaluate either network at a point.

```python
# WHY: Inspect the supplied weight arrays and their algebraic structure without evaluating a network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    nz = a[a != 0]
    print(name, a.shape, "nonzero", len(nz), "range", (a.min(), a.max()),
          "unique", len(np.unique(a)))
os.makedirs("/work", exist_ok=True)
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Only inspects weight statistics; no network is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A_W1 (256, 16) nonzero 3799 range (np.float64(-44.0), np.float64(36.0)) unique 87
A_b1 (256,) nonzero 252 range (np.float64(-30.5), np.float64(361.0)) unique 99
A_W2 (256, 256) nonzero 55956 range (np.float64(-304.0), np.float64(216.0)) unique 1511
A_b2 (256,) nonzero 256 range (np.float64(-1866.125), np.float64(3169.5)) unique 256
A_W3 (256, 256) nonzero 52671 range (np.float64(-152.0), np.float64(128.0)) unique 337
A_b3 (256,) nonzero 256 range (np.float64(-3509.75), np.float64(3708.5)) unique 256
A_W4 (1, 256) nonzero 227 range (np.float64(-624.0), np.float64(819.0)) unique 87
A_b4 (1,) nonzero 1 range (np.float64(-94887.1875), np.float64(-94887.1875)) unique 1
B_W1 (256, 16) nonzero 3798 range (np.float64(-16.0), np.float64(22.0)) unique 82
B_b1 (256,) nonzero 249 range (np.float64(-35.5), np.float64(144.0)) unique 99
B_W2 (256, 256) nonzero 56173 range (np.float64(-152.0), np.float64(400.0)) unique 1482
B_b2 (256,) nonzero 256 range (np.float64(-705.75), np.float64(674.75)) unique 254
B_W3 (256, 256) nonzero 53325 range (np.float64(-896.0), np.float64(528.0)) unique 347
B_b3 (256,) nonzero 256 range (np.float64(-2049.625), np.float64(6796.5)) unique 254
B_W4 (1, 256) nonzero 232 range (np.float64(-702.0), np.float64(1092.0)) unique 88
B_b4 (1,) nonzero 1 range (np.float64(-111531.859375), np.float64(-111531.859375)) unique 1

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

The weights have substantial algebraic structure. I’ll combine proportional ReLU expressions across both networks and classify provably inactive or linear units using exact integer arithmetic.

```python
# WHY: Build the requested certificate using exact affine algebra and box bounds, not point evaluations.
import numpy as np, math, pickle, time
from functools import reduce

w = dict(np.load("/work/weights.npz"))
start = time.time()

def denom(a):
    return max(float(v).as_integer_ratio()[1] for v in a.flat)

def integers(a, d):
    out = np.empty(a.shape, dtype=object)
    for ind in np.ndindex(a.shape):
        n, q = float(a[ind]).as_integer_ratio()
        assert d % q == 0
        out[ind] = n * (d // q)
    return out

H = {n: np.concatenate([np.zeros((16,1), dtype=object),
                        np.eye(16, dtype=object)], axis=1) for n in "AB"}
P = 1
lo = [1] + [-1]*16
hi = [1] + [1]*16
cert = {n: {k: np.full((3,256), 1.0 if k == "scale" else 0.0)
            for k in ["kind","group","scale"]} for n in "AB"}
layers = []

for l in range(1,4):
    Q = max(denom(w[f"{n}_{t}{l}"]) for n in "AB" for t in ["W","b"])
    D = P*Q
    Z = {}
    for n in "AB":
        Z[n] = integers(w[f"{n}_W{l}"], Q) @ H[n]
        Z[n][:,0] += integers(w[f"{n}_b{l}"], Q)*P
    groups, lookup, records = [], {}, {}
    for n in "AB":
        records[n] = []
        for i,row in enumerate(Z[n]):
            lb = sum(int(c)*(lo[j] if c >= 0 else hi[j]) for j,c in enumerate(row))
            ub = sum(int(c)*(hi[j] if c >= 0 else lo[j]) for j,c in enumerate(row))
            if ub <= 0:
                kind,g,snum = 0,0,0
            elif lb >= 0:
                kind,g,snum = 1,0,0
            else:
                kind = 2
                snum = reduce(math.gcd, (abs(int(v)) for v in row))
                key = tuple(int(v)//snum for v in row)
                if key not in lookup:
                    g = len(groups)
                    lookup[key] = g
                    assert ub % snum == 0
                    groups.append({"e":key, "upper":max(0,ub//snum), "first":(n,i)})
                g = lookup[key]
                s = snum/D
                assert 1e-12 <= s <= 1e12
                a,b = float(s).as_integer_ratio()
                assert a*D == snum*b
                cert[n]["scale"][l-1,i] = s
            cert[n]["kind"][l-1,i] = kind
            cert[n]["group"][l-1,i] = g
            records[n].append((kind,g,snum,lb,ub))
    olddim = len(lo)
    newdim = olddim+len(groups)
    for n in "AB":
        Hnew = np.zeros((256,newdim), dtype=object)
        for i,(kind,g,snum,lb,ub) in enumerate(records[n]):
            if kind == 1:
                Hnew[i,:olddim] = Z[n][i]
            elif kind == 2:
                Hnew[i,olddim+g] = snum
        H[n] = Hnew
    lo += [0]*len(groups)
    hi += [g["upper"] for g in groups]
    layers.append({"Z":Z, "D":D, "groups":groups, "records":records,
                   "old_dim":olddim, "H":H.copy(), "lo":lo.copy(), "hi":hi.copy()})
    P = D
    print("layer",l,"groups",len(groups),"denominator",D, "dimension",newdim)
    for n in "AB":
        print(n, "kind counts",np.bincount(cert[n]["kind"][l-1].astype(int),minlength=3),
              "scale range", (cert[n]["scale"][l-1].min(),cert[n]["scale"][l-1].max()))
    assert len(groups) <= 512

Q = max(denom(w[f"{n}_{t}4"]) for n in "AB" for t in ["W","b"])
Y = {}
for n in "AB":
    Y[n] = integers(w[f"{n}_W4"],Q) @ H[n]
    Y[n][0,0] += int(integers(w[f"{n}_b4"],Q)[0])*P
diff = Y["A"][0]-Y["B"][0]
nonzero = [(i,int(c)) for i,c in enumerate(diff) if c]
print("Output difference denominator:",P*Q)
print("Nonzero output-difference coefficients:",nonzero)
print("Elapsed seconds",time.time()-start)
with open("/work/algebra.pkl","wb") as f:
    pickle.dump({"layers":layers,"cert":cert,"Y":Y,"Yden":P*Q,"diff":diff},f)
if not nonzero:
    answer = {"verdict":np.ones(1), "x":np.zeros(16)}
    for n in "AB":
        for k in ["kind","group","scale"]:
            answer[n.lower()+"_"+k] = cert[n][k]
    np.savez("/work/answer.npz",**answer)
    print("Exact output expressions are identical; saved certificate.")
```

> **Reviewer note on this step (code): allowed.** Exact symbolic affine composition and interval bounds over the whole box; no concrete input is evaluated and nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
layer 1 groups 187 denominator 64 dimension 204
A kind counts [  4  16 236] scale range (np.float64(0.015625), np.float64(1.0))
B kind counts [  7  13 236] scale range (np.float64(0.015625), np.float64(1.0))
layer 2 groups 198 denominator 1048576 dimension 402
A kind counts [  5  14 237] scale range (np.float64(0.000244140625), np.float64(1.0))
B kind counts [  4  11 241] scale range (np.float64(0.000244140625), np.float64(1.0))
layer 3 groups 187 denominator 4294967296 dimension 589
A kind counts [  9  13 234] scale range (np.float64(1.52587890625e-05), np.float64(1.0))
B kind counts [  4  15 237] scale range (np.float64(1.52587890625e-05), np.float64(1.0))
Output difference denominator: 549755813888
Nonzero output-difference coefficients: []
Elapsed seconds 2.3794729709625244
Exact output expressions are identical; saved certificate.

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The exact construction produced identical output expressions, indicating Case E. I’ll independently verify the saved certificate using rational arithmetic and the checker’s stated rules.

```python
# WHY: Independently verify the saved certificate exactly, without evaluating either network at any input.
import numpy as np, time
from fractions import Fraction as F

start = time.time()
w = dict(np.load("/work/weights.npz"))
ans = dict(np.load("/work/answer.npz"))
bounds = {("x",j):(F(-1),F(1)) for j in range(16)}
H = {n:[{("x",j):F(1)} for j in range(16)] for n in "AB"}

def expression(weights, bias, previous):
    z = {None:F(float(bias))}
    for v,h in zip(weights,previous):
        if v != 0:
            q = F(float(v))
            for k,c in h.items():
                z[k] = z.get(k,F(0)) + q*c
    return {k:c for k,c in z.items() if c}

def interval(z):
    lower = upper = z.get(None,F(0))
    for k,c in z.items():
        if k is None:
            continue
        a,b = bounds[k]
        lower += c*(a if c >= 0 else b)
        upper += c*(b if c >= 0 else a)
    return lower,upper

for layer in range(1,4):
    definitions = {}
    nextH = {}
    for n in "AB":
        prefix = n.lower()+"_"
        units = []
        for i in range(256):
            z = expression(w[f"{n}_W{layer}"][i],w[f"{n}_b{layer}"][i],H[n])
            lower,upper = interval(z)
            kind = int(ans[prefix+"kind"][layer-1,i])
            group = int(ans[prefix+"group"][layer-1,i])
            scale = F(float(ans[prefix+"scale"][layer-1,i]))
            if kind == 0:
                assert upper <= 0, (n,layer,i,"inactive")
                h = {}
            elif kind == 1:
                assert lower >= 0, (n,layer,i,"linear")
                h = z
            else:
                assert kind == 2 and scale > 0
                normalized = {k:c/scale for k,c in z.items()}
                if group in definitions:
                    assert normalized == definitions[group], (n,layer,i,"group")
                else:
                    definitions[group] = normalized
                    _,u = interval(normalized)
                    bounds[("g",layer,group)] = (F(0),max(F(0),u))
                h = {("g",layer,group):scale}
            units.append(h)
        nextH[n] = units
    H = nextH
    print("Verified layer",layer,"with",len(definitions),"shared groups.")

outputs = {n:expression(w[f"{n}_W4"][0],w[f"{n}_b4"][0],H[n]) for n in "AB"}
assert outputs["A"] == outputs["B"]
assert ans["verdict"].tolist() == [1.0]
print("PASS: all interval claims, proportionality claims, and output equality checked exactly.")
print("Elapsed seconds:",time.time()-start)
```

> **Reviewer note on this step (code): allowed.** Rational re-check of the certificate over symbolic variables bounded by the box, with no point evaluation.

**Test harness** (ran the program)

~~~~text
Verified layer 1 with 187 shared groups.
Verified layer 2 with 198 shared groups.
Verified layer 3 with 187 shared groups.
PASS: all interval claims, proportionality claims, and output equality checked exactly.
Elapsed seconds: 3.1400530338287354

[passes left 50 of 50; replies left 87 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 4: Astra

The independent rational verifier passed every certificate claim and confirmed exact output equality. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 5: Astra

Case E: the networks are equal throughout the box. The independent rational-verification block checked all certificate claims and exact output equality; CHECK confirmed the file format. No EXECUTE passes were used, and no uncertainty remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
