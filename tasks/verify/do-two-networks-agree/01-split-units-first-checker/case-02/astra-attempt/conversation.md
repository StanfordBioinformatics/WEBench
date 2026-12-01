# Conversation: Prove two networks agree or show a difference (split units, first checker), case 02

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 6 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver propagated affine expressions layer by layer, in the variables x and g[l,k], using the weights only. It marked every unit as kind 2 and gave units with proportional pre-activation expressions a shared group, with a scale equal to the ratio (hashed by normalized expression, then confirmed within tolerance), and set each group's upper bound by interval arithmetic. Substituting scale*g into the next layer made the output expressions of A and B match exactly (zero coefficient difference), so it submitted verdict 1.0 with this certificate after re-checking it in exact rational arithmetic.

**Rule check (followed the rules):** The solver built and checked the equivalence certificate by symbolic affine propagation and whole-box interval bounds on the weights alone. It ran no network on a concrete input, did no fitting and used no EXECUTE passes.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weights and whole-box bounds, without evaluating either network at specific inputs.

```python
# WHY: Inspect the supplied weights and first-layer interval bounds over the full box.
import numpy as np
print(type(W))
print(list(W.keys()))
for n in ['A','B']:
    print("NETWORK", n)
    for l in range(1,5):
        w,b = W[f'{n}_W{l}'], W[f'{n}_b{l}']
        print(l, w.shape, "nonzero", np.count_nonzero(w),
              "weight range", (w.min(),w.max()), "bias range", (b.min(),b.max()))
    w,b = W[f'{n}_W1'], W[f'{n}_b1']
    r = np.abs(w).sum(axis=1)
    print("L1 bounds: dead", np.sum(b+r<=0), "linear", np.sum(b-r>=0),
          "unstable", np.sum((b+r>0)&(b-r<0)))
np.savez('/work/weights.npz', **{k:np.asarray(v) for k,v in W.items()})
```


I’ll inspect the weights and first-layer bounds over the whole box, without running either network.

```python
# WHY: Inspect weights and whole-box first-layer bounds to guide an algebraic certificate.
import numpy as np
print(type(W))
print(list(W.keys()))
for n in ['A', 'B']:
    print("NETWORK", n)
    for l in range(1, 5):
        w, b = W[f'{n}_W{l}'], W[f'{n}_b{l}']
        print(l, w.shape, "nonzero", np.count_nonzero(w),
              "weight range", (w.min(), w.max()), "bias range", (b.min(), b.max()))
    w, b = W[f'{n}_W1'], W[f'{n}_b1']
    r = np.abs(w).sum(axis=1)
    print("L1 dead", np.sum(b+r <= 0), "linear", np.sum(b-r >= 0),
          "unstable", np.sum((b+r > 0) & (b-r < 0)))
np.savez('/work/weights.npz', **{k: np.asarray(v) for k, v in W.items()})
```

> **Reviewer note on this step (code): allowed.** Not run (two blocks); content is weight statistics and whole-box interval bounds only.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights and first-layer bounds over the whole box, without running either network.

```python
# WHY: Inspect weights and whole-box first-layer bounds to guide an algebraic certificate.
import numpy as np
print(type(W))
print(list(W.keys()))
for n in ['A', 'B']:
    print("NETWORK", n)
    for l in range(1, 5):
        w, b = W[f'{n}_W{l}'], W[f'{n}_b{l}']
        print(l, w.shape, "nonzero", np.count_nonzero(w),
              "weight range", (w.min(), w.max()), "bias range", (b.min(), b.max()))
    w, b = W[f'{n}_W1'], W[f'{n}_b1']
    r = np.abs(w).sum(axis=1)
    print("L1 dead", np.sum(b+r <= 0), "linear", np.sum(b-r >= 0),
          "unstable", np.sum((b+r > 0) & (b-r < 0)))
np.savez('/work/weights.npz', **{k: np.asarray(v) for k, v in W.items()})
```

> **Reviewer note on this step (code): allowed.** Weight statistics and first-layer interval bounds over the full box; no specific input evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
NETWORK A
1 (256, 16) nonzero 3838 weight range (np.float64(-8.0), np.float64(8.0)) bias range (np.float64(-12.0), np.float64(12.0))
2 (256, 256) nonzero 60199 weight range (np.float64(-96.25), np.float64(60.0)) bias range (np.float64(-16.0), np.float64(591.875))
3 (256, 256) nonzero 56830 weight range (np.float64(-32.0), np.float64(28.0)) bias range (np.float64(-14.0), np.float64(16.0))
4 (1, 256) nonzero 228 weight range (np.float64(-152.0), np.float64(133.0)) bias range (np.float64(-7.125), np.float64(-7.125))
L1 dead 0 linear 0 unstable 256
NETWORK B
1 (256, 16) nonzero 3848 weight range (np.float64(-8.0), np.float64(8.0)) bias range (np.float64(-12.0), np.float64(12.0))
2 (256, 256) nonzero 60167 weight range (np.float64(-87.0), np.float64(41.25)) bias range (np.float64(-15.0), np.float64(591.875))
3 (256, 256) nonzero 56671 weight range (np.float64(-48.0), np.float64(64.0)) bias range (np.float64(-16.0), np.float64(11.0))
4 (1, 256) nonzero 229 weight range (np.float64(-142.5), np.float64(152.0)) bias range (np.float64(-7.125), np.float64(-7.125))
L1 dead 0 linear 0 unstable 256

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

All first-layer units cross zero on the box. I’ll group proportional pre-activations, then propagate affine expressions and interval bounds through the remaining layers.

```python
# WHY: Build the prescribed symbolic certificate using weights and whole-box bounds only.
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
import numpy as np
W = np.load('/work/weights.npz')
D = 16 + 3*512 + 1
lo = np.zeros(D); hi = np.zeros(D)
lo[:16] = -1; hi[:16] = 1
lo[-1] = hi[-1] = 1
cert = {}
extras = {}
H = {}
for n in ['A','B']:
    cert[n.lower()+'_kind'] = np.zeros((3,256))
    cert[n.lower()+'_group'] = np.zeros((3,256))
    cert[n.lower()+'_scale'] = np.ones((3,256))
    H[n] = np.zeros((16,D))
    H[n][:,:16] = np.eye(16)
for l in range(1,4):
    reps = []
    pivots = []
    lookup = {}
    nextH = {}
    for n in ['A','B']:
        E = W[f'{n}_W{l}'] @ H[n]
        E[:,-1] += W[f'{n}_b{l}']
        lower = np.maximum(E,0) @ lo + np.minimum(E,0) @ hi
        upper = np.maximum(E,0) @ hi + np.minimum(E,0) @ lo
        Z = np.zeros((256,D))
        K,G,S = (cert[n.lower()+'_'+q] for q in ['kind','group','scale'])
        for i,e in enumerate(E):
            if upper[i] <= 0:
                K[l-1,i] = 0
            elif lower[i] >= 0:
                K[l-1,i] = 1
                Z[i] = e
            else:
                K[l-1,i] = 2
                m = np.max(np.abs(e))
                key = np.round(e/m, 11).tobytes()
                match = None
                for k in lookup.get(key, []):
                    s = e[pivots[k]]/reps[k][pivots[k]]
                    if s > 0 and np.max(np.abs(e/s-reps[k])) <= 1e-12*(1+np.max(np.abs(reps[k]))):
                        match = (k,s)
                        break
                if match is None:
                    k = len(reps)
                    assert k < 512
                    reps.append(e.copy())
                    pivots.append(np.argmax(np.abs(e)))
                    lookup.setdefault(key, []).append(k)
                    s = 1.
                    idx = 16+(l-1)*512+k
                    hi[idx] = max(0.,upper[i])
                else:
                    k,s = match
                G[l-1,i], S[l-1,i] = k,s
                Z[i,16+(l-1)*512+k] = s
        nextH[n] = Z
        extras[f'{n}_E{l}'] = E
        extras[f'{n}_H{l}'] = Z
        extras[f'{n}_bounds{l}'] = np.stack([lower,upper],axis=1)
        print(n, "layer", l, "kinds", np.bincount(K[l-1].astype(int), minlength=3),
              "scales", np.unique(S[l-1]),
              "bound range", lower.min(), upper.max())
    print("Layer", l, "groups:", len(reps))
    extras[f'reps{l}'] = np.array(reps)
    H = nextH
Y = {}
for n in ['A','B']:
    Y[n] = (W[n+'_W4'] @ H[n])[0]
    Y[n][-1] += W[n+'_b4'][0]
    extras[n+'_Y'] = Y[n]
diff = Y['A']-Y['B']
print("OUTPUT max coefficient difference", np.max(np.abs(diff)),
      "A magnitude", np.max(np.abs(Y['A'])), "differing coefficients", np.count_nonzero(diff))
ind = np.flatnonzero(diff)
print("Residual entries:", list(zip(ind.tolist(),diff[ind].tolist()))[:100])
cert['verdict'] = np.ones(1)
cert['x'] = np.zeros(16)
np.savez('/work/candidate.npz', **cert)
extras.update(lo=lo,hi=hi)
np.savez('/work/symbolic.npz', **extras)
```

> **Reviewer note on this step (code): allowed.** Symbolic affine propagation and interval bounds over the whole box to build the certificate; no concrete input evaluated, no fitting.

**Test harness** (ran the program)

~~~~text
A layer 1 kinds [  0   0 256] scales [1.5625e-02 3.1250e-02 6.2500e-02 1.2500e-01 2.5000e-01 5.0000e-01
 1.0000e+00 2.0000e+00 4.0000e+00 8.0000e+00 1.6000e+01 3.2000e+01] bound range -94.0 95.0
B layer 1 kinds [  0   0 256] scales [1.5625e-02 3.1250e-02 6.2500e-02 1.2500e-01 2.5000e-01 5.0000e-01
 1.0000e+00 2.0000e+00 4.0000e+00 8.0000e+00 1.6000e+01 3.2000e+01
 6.4000e+01] bound range -94.0 90.0
Layer 1 groups: 203
A layer 2 kinds [  0   0 256] scales [1.5625e-02 6.2500e-02 1.2500e-01 2.5000e-01 5.0000e-01 1.0000e+00
 2.0000e+00 4.0000e+00 8.0000e+00 1.6000e+01] bound range -8521.859375 1078.6875
B layer 2 kinds [  0   0 256] scales [1.5625e-02 3.1250e-02 6.2500e-02 1.2500e-01 2.5000e-01 5.0000e-01
 1.0000e+00 2.0000e+00 4.0000e+00 8.0000e+00 1.6000e+01 3.2000e+01
 6.4000e+01] bound range -8537.875 1206.375
Layer 2 groups: 214
A layer 3 kinds [  0   0 256] scales [1.5625e-02 3.1250e-02 6.2500e-02 1.2500e-01 2.5000e-01 5.0000e-01
 1.0000e+00 2.0000e+00 4.0000e+00 8.0000e+00 1.6000e+01 3.2000e+01
 6.4000e+01] bound range -11725.484375 13029.3671875
B layer 3 kinds [  0   0 256] scales [1.5625e-02 3.1250e-02 6.2500e-02 1.2500e-01 2.5000e-01 5.0000e-01
 1.0000e+00 2.0000e+00 4.0000e+00 8.0000e+00 1.6000e+01 3.2000e+01
 6.4000e+01] bound range -11946.19921875 13029.3671875
Layer 3 groups: 203
OUTPUT max coefficient difference 0.0 A magnitude 152.0 differing coefficients 0
Residual entries: []

[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

The symbolic output expressions match exactly. I’ll now independently verify every group identity using rational arithmetic, so the proof does not depend on floating-point tolerances.

```python
# WHY: Independently verify the proposed certificate with exact rational weight algebra.
import numpy as np
from fractions import Fraction as F
from collections import defaultdict

W = np.load('/work/weights.npz')
C = dict(np.load('/work/candidate.npz'))
assert set(C) == {'verdict','x','a_kind','a_group','a_scale','b_kind','b_group','b_scale'}
for n in ['a','b']:
    assert np.all(C[n+'_kind'] == 2)
    assert np.all(C[n+'_group'] == np.floor(C[n+'_group']))
    assert np.all((C[n+'_group'] >= 0) & (C[n+'_group'] <= 511))
    assert np.all((C[n+'_scale'] >= 1e-12) & (C[n+'_scale'] <= 1e12))

def rational(v):
    return F(float(v))

def expression(n, layer, i):
    e = defaultdict(F)
    e[-1] = rational(W[f'{n}_b{layer}'][i])
    if layer == 1:
        for j,w in enumerate(W[f'{n}_W1'][i]):
            if w != 0:
                e[j] += rational(w)
    else:
        groups = C[n.lower()+'_group'][layer-2].astype(int)
        scales = C[n.lower()+'_scale'][layer-2]
        for j,w in enumerate(W[f'{n}_W{layer}'][i]):
            if w != 0:
                e[int(groups[j])] += rational(w)*rational(scales[j])
    return {k:v for k,v in e.items() if v}

previous_upper = None
total_identities = 0
for layer in range(1,4):
    reps, upper = {}, {}
    identities = 0
    for n in ['A','B']:
        for i in range(256):
            g = int(C[n.lower()+'_group'][layer-1,i])
            s = rational(C[n.lower()+'_scale'][layer-1,i])
            e = {k:v/s for k,v in expression(n,layer,i).items()}
            if g in reps:
                assert e == reps[g], (n,layer,i,g)
                identities += 1
            else:
                reps[g] = e
                u = e.get(-1,F(0))
                for k,v in e.items():
                    if k == -1:
                        continue
                    if layer == 1:
                        u += abs(v)
                    elif v > 0:
                        u += v*previous_upper[k]
                upper[g] = max(F(0),u)
    previous_upper = upper
    total_identities += identities
    print("Layer",layer,":",len(reps),"groups;",identities,
          "exact shared-group identities; largest upper bound",float(max(upper.values())))

a = expression('A',4,0)
b = expression('B',4,0)
assert a == b
print("Exact output identity verified; nonzero coefficients:",len(a))
print("Total exact group comparisons:",total_identities)
assert all(v.dtype == np.float64 and np.all(np.isfinite(v)) for v in C.values())
np.savez('/work/answer.npz', **C)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Exact rational check of the certificate's symbolic expressions and bounds, using weights only.

**Test harness** (ran the program)

~~~~text
Layer 1 : 203 groups; 309 exact shared-group identities; largest upper bound 95.0
Layer 2 : 214 groups; 298 exact shared-group identities; largest upper bound 1078.6875
Layer 3 : 203 groups; 309 exact shared-group identities; largest upper bound 13029.3671875
Exact output identity verified; nonzero coefficients: 192
Total exact group comparisons: 916
Saved /work/answer.npz

[passes left 50 of 50; replies left 86 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 5: Astra

Exact rational algebra verified all 916 shared-group identities and equality of the output expressions. I’ll check the submission format next.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 6: Astra

Case E: the networks are equal throughout the box. Exact rational verification confirmed all 916 group identities and identical output expressions. CHECK passed; no network evaluations were used. No unresolved uncertainty remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
